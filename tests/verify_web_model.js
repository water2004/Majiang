const fs = require("fs");
const vm = require("vm");

const runtimeCode = fs.readFileSync("mahjong_ai/assets/web/model_runtime.js", "utf8");
const context = {
  console,
  Math,
  Float32Array,
  Error,
  window: {},
};
vm.createContext(context);
vm.runInContext(runtimeCode, context);

const manifest = JSON.parse(fs.readFileSync("mahjong_ai/assets/web/model/manifest.json", "utf8"));
const weightsBuffer = fs.readFileSync("mahjong_ai/assets/web/model/weights.bin");
const weights = new Float32Array(weightsBuffer.buffer, weightsBuffer.byteOffset, weightsBuffer.byteLength / 4);
const runtime = new context.window.DiscardValueNetworkRuntime(manifest, weights);

const inputPath = process.argv[2];
const payload = JSON.parse(fs.readFileSync(inputPath, "utf8"));
const actual = runtime.predictActions(payload.hand, payload.discards, payload.actions);

let maxAbsDiff = 0.0;
for (let i = 0; i < actual.length; i += 1) {
  maxAbsDiff = Math.max(maxAbsDiff, Math.abs(actual[i] - payload.expected[i]));
}

console.log(JSON.stringify({ actual, expected: payload.expected, maxAbsDiff }));
if (maxAbsDiff > 1e-4) {
  process.exit(1);
}
