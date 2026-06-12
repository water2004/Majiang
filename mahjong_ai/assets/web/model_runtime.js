class DiscardValueNetworkRuntime {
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

  static async load(manifestUrl = "/model/manifest.json") {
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
    return new DiscardValueNetworkRuntime(manifest, weights);
  }

  tensor(name) {
    const tensor = this.tensors.get(name);
    if (!tensor) throw new Error(`missing tensor: ${name}`);
    return tensor;
  }

  predictActions(handCounts, discardCounts, actions) {
    return actions.map((action) => this.forwardOne(handCounts, discardCounts, action));
  }

  forwardOne(handCounts, discardCounts, action) {
    const actionIndex = Math.max(0, Math.min(33, Math.round(action)));
    const embedding = this.tensor("action_embedding.weight").data;
    const features = new Float32Array(148);

    for (let i = 0; i < 12; i += 1) {
      features[i] = embedding[actionIndex * 12 + i];
    }

    for (let i = 0; i < 34; i += 1) {
      const hand = clamp(Number(handCounts[i]) || 0, 0, 4) / 4.0;
      const discards = clamp(Number(discardCounts[i]) || 0, 0, 4) / 4.0;
      const visible = clamp(hand + discards, 0, 4) / 4.0;
      features[12 + i] = hand;
      features[46 + i] = discards;
      features[80 + i] = visible;
      features[114 + i] = 1.0 - visible;
    }

    const normalized = layerNorm(features, this.tensor("input_norm.weight").data, this.tensor("input_norm.bias").data);
    let hidden = linear(normalized, this.tensor("input_proj.0.weight"), this.tensor("input_proj.0.bias"));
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

window.DiscardValueNetworkRuntime = DiscardValueNetworkRuntime;
