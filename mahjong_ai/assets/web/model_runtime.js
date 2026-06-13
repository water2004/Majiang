class ActionValueNetworkRuntime {
  constructor(manifest, weights) {
    this.manifest = manifest;
    this.buffer = weights;
    this.tensors = new Map();
    for (const entry of manifest.tensors) {
      this.tensors.set(entry.name, {
        shape: entry.shape,
        data: weights.subarray(entry.offset, entry.offset + entry.length),
      });
    }
  }

  static async load(manifestUrl = "./model/manifest.json") {
    const manifestResponse = await fetch(manifestUrl, { cache: "no-store" });
    if (!manifestResponse.ok) {
      throw new Error(`cannot load web model manifest: ${manifestResponse.status}`);
    }
    const manifest = await manifestResponse.json();
    const baseUrl = new URL(manifestUrl, window.location.href);
    const weightsUrl = new URL(manifest.weightsFile, baseUrl);
    const weightsResponse = await fetch(weightsUrl, { cache: "no-store" });
    if (!weightsResponse.ok) {
      throw new Error(`cannot load web model weights: ${weightsResponse.status}`);
    }
    const weights = new Float32Array(await weightsResponse.arrayBuffer());
    if (weights.length !== manifest.totalFloats) {
      throw new Error(`web model weight size mismatch: expected ${manifest.totalFloats}, got ${weights.length}`);
    }
    return new ActionValueNetworkRuntime(manifest, weights);
  }

  tensor(name) {
    const tensor = this.tensors.get(name);
    if (!tensor) throw new Error(`missing tensor: ${name}`);
    return tensor;
  }

  predictActions(handCounts, visibleCounts, actions, context = {}) {
    return actions.map((action) => this.forwardOne(handCounts, visibleCounts, action, context));
  }

  forwardOne(handCounts, visibleCounts, action, context = {}) {
    const normalized = normalizeAction(action);
    const actionType = clamp(Math.round(normalized[0]), 0, 6);
    const actionTile = clamp(Math.round(normalized[1]), -1, 33);
    const tileSlot = actionTile + 1;
    const phase = clamp(Math.round(Number(context.phase) || 0), 0, 1);
    const features = new Float32Array(164);
    let cursor = 0;

    cursor = copyEmbedding(features, cursor, this.tensor("action_type_embedding.weight").data, actionType, 8);
    cursor = copyEmbedding(features, cursor, this.tensor("tile_embedding.weight").data, tileSlot, 12);
    cursor = copyEmbedding(features, cursor, this.tensor("phase_embedding.weight").data, phase, 4);

    features[cursor++] = clamp(Number(context.meldCount) || 0, 0, 4) / 4.0;
    features[cursor++] = context.ready ? 1.0 : 0.0;
    features[cursor++] = (clamp(Number(context.drawnIndex ?? -1), -1, 33) + 1.0) / 34.0;
    features[cursor++] = (clamp(Number(context.lastDiscard ?? -1), -1, 33) + 1.0) / 34.0;

    for (let i = 0; i < 34; i += 1) {
      features[cursor++] = clamp(Number(handCounts[i]) || 0, 0, 4) / 4.0;
    }
    for (let i = 0; i < 34; i += 1) {
      features[cursor++] = clamp(Number(visibleCounts[i]) || 0, 0, 4) / 4.0;
    }

    const meldCounts = context.meldCounts || [];
    for (let i = 0; i < 34; i += 1) {
      features[cursor++] = clamp(Number(meldCounts[i]) || 0, 0, 4) / 4.0;
    }
    for (let i = 0; i < 34; i += 1) {
      const visible = clamp(Number(visibleCounts[i]) || 0, 0, 4) / 4.0;
      features[cursor++] = 1.0 - clamp(visible, 0, 1);
    }

    const normalizedFeatures = layerNorm(features, this.tensor("input_norm.weight").data, this.tensor("input_norm.bias").data);
    let hidden = linear(normalizedFeatures, this.tensor("input_proj.0.weight"), this.tensor("input_proj.0.bias"));
    hidden = layerNorm(hidden, this.tensor("input_proj.1.weight").data, this.tensor("input_proj.1.bias").data);
    siluInPlace(hidden);

    for (let block = 0; block < 3; block += 1) {
      hidden = this.residualBlock(hidden, block);
    }

    let value = linear(hidden, this.tensor("value_head.0.weight"), this.tensor("value_head.0.bias"));
    siluInPlace(value);
    value = linear(value, this.tensor("value_head.2.weight"), this.tensor("value_head.2.bias"));
    return value[0];
  }

  residualBlock(input, block) {
    const prefix = `backbone.${block}.layers`;
    let hidden = linear(input, this.tensor(`${prefix}.0.weight`), this.tensor(`${prefix}.0.bias`));
    hidden = layerNorm(hidden, this.tensor(`${prefix}.1.weight`).data, this.tensor(`${prefix}.1.bias`).data);
    siluInPlace(hidden);
    hidden = linear(hidden, this.tensor(`${prefix}.4.weight`), this.tensor(`${prefix}.4.bias`));
    hidden = layerNorm(hidden, this.tensor(`${prefix}.5.weight`).data, this.tensor(`${prefix}.5.bias`).data);

    const output = new Float32Array(input.length);
    for (let i = 0; i < input.length; i += 1) {
      const value = input[i] + hidden[i];
      output[i] = value / (1.0 + Math.exp(-value));
    }
    return output;
  }
}

function normalizeAction(action) {
  if (Array.isArray(action)) return action;
  return [0, action];
}

function copyEmbedding(output, cursor, embedding, row, width) {
  const offset = row * width;
  for (let i = 0; i < width; i += 1) {
    output[cursor + i] = embedding[offset + i];
  }
  return cursor + width;
}

function clamp(value, minValue, maxValue) {
  return Math.max(minValue, Math.min(maxValue, value));
}

function layerNorm(input, weight, bias, epsilon = 1e-5) {
  let mean = 0.0;
  for (let i = 0; i < input.length; i += 1) mean += input[i];
  mean /= input.length;

  let variance = 0.0;
  for (let i = 0; i < input.length; i += 1) {
    const delta = input[i] - mean;
    variance += delta * delta;
  }
  variance /= input.length;

  const scale = 1.0 / Math.sqrt(variance + epsilon);
  const output = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    output[i] = (input[i] - mean) * scale * weight[i] + bias[i];
  }
  return output;
}

function linear(input, weightTensor, biasTensor) {
  const weight = weightTensor.data;
  const bias = biasTensor.data;
  const outFeatures = weightTensor.shape[0];
  const inFeatures = weightTensor.shape[1];
  const output = new Float32Array(outFeatures);

  for (let out = 0; out < outFeatures; out += 1) {
    let sum = bias[out];
    const rowOffset = out * inFeatures;
    for (let i = 0; i < inFeatures; i += 1) {
      sum += weight[rowOffset + i] * input[i];
    }
    output[out] = sum;
  }
  return output;
}

function siluInPlace(values) {
  for (let i = 0; i < values.length; i += 1) {
    const value = values[i];
    values[i] = value / (1.0 + Math.exp(-value));
  }
  return values;
}

window.ActionValueNetworkRuntime = ActionValueNetworkRuntime;
