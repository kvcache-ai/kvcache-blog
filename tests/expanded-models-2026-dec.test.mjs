import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { loadModelsData } from "../scripts/lib/kv-cache-lab-traces.mjs";

const require = createRequire(import.meta.url);
const calculator = require("../assets/js/kv-cache-calculator.js");

const data = loadModelsData(
  fileURLToPath(new URL("../data/kv_cache_calculator/models.yaml", import.meta.url)),
);
const catalog = JSON.parse(
  readFileSync(new URL("../data/kv_cache_calculator/model_catalog.json", import.meta.url), "utf8"),
);
const models = calculator.expandModelCatalog(data.models, catalog);
const options = {
  precisionOptions: data.precision_options,
  indexerPrecisionOptions: data.indexer_precision_options,
  recurrentStatePrecisionOptions: data.recurrent_state_precision_options,
};

function findModel(id) {
  const model = models.find((entry) => entry.id === id);
  assert.ok(model, `missing model ${id}`);
  return model;
}

test("Qwen4-35B-A3B uses 10 QSA layers, 30 GDN layers, and PLE state", () => {
  const model = findModel("qwen4-35b-a3b");
  const base = calculator.calculate(
    model,
    {
      tokens: 1024,
      sequences: 1,
      tensorParallel: 1,
      includeLinearAttentionState: false,
    },
    options,
  );
  const fullKvBytes = 1024 * 10 * 2 * 2 * 256 * 2;
  const qsaIdxBytes = (1024 / 4) * 10 * 1 * 128 * 2;
  assert.equal(base.totalBytes, fullKvBytes + qsaIdxBytes);

  const withState = calculator.calculate(
    model,
    {
      tokens: 1024,
      sequences: 1,
      tensorParallel: 1,
      includeLinearAttentionState: true,
    },
    options,
  );
  assert.ok(withState.totalBytes > base.totalBytes);
});

test("GLM-5.4 counts 78-layer MLA KV, 28-layer capped loop SWA KV, and 21-layer DSA indexer", () => {
  const model = findModel("glm-5.4");
  const res = calculator.calculate(
    model,
    {
      tokens: 1024,
      sequences: 1,
      tensorParallel: 1,
      precision: "bf16_fp16",
      indexerPrecision: "bf16_fp16",
      includeDraftKvCache: false,
    },
    options,
  );
  const mainKvBytes = 1024 * 78 * (512 + 64) * 2;
  const loopSwaBytes = 128 * 28 * (512 + 64) * 2;
  const indexerBytes = 1024 * 21 * 128 * 2;
  assert.equal(res.totalBytes, mainKvBytes + loopSwaBytes + indexerBytes);

  const kvPerTok = res.elementPlan.components.find(([name]) => name === "KV elements per token")[1];
  const loopSwaPerTok = res.elementPlan.components.find(([name]) => name === "Loop SWA KV elements per token (average)")[1];
  const idxPerTok = res.elementPlan.components.find(([name]) => name === "Indexer elements per token")[1];
  const totalPerTok = res.elementPlan.components.find(([name]) => name === "Per-token elements")[1];
  assert.equal(kvPerTok, 44928);
  assert.equal(loopSwaPerTok, 2016);
  assert.equal(idxPerTok, 2688);
  assert.equal(kvPerTok + loopSwaPerTok + idxPerTok, totalPerTok);
  assert.equal(totalPerTok, 49632);

  const shortRes = calculator.calculate(
    model,
    {
      tokens: 64,
      sequences: 1,
      tensorParallel: 1,
      precision: "bf16_fp16",
      indexerPrecision: "bf16_fp16",
      includeDraftKvCache: false,
    },
    options,
  );
  const shortMainKv = 64 * 78 * 576 * 2;
  const shortLoopSwa = 64 * 28 * 576 * 2;
  const shortIndexer = 64 * 21 * 128 * 2;
  assert.equal(shortRes.totalBytes, shortMainKv + shortLoopSwa + shortIndexer);
});

test("Inkling-2-Mini counts 48 effective looped layer visits (8 global + 40 SWA) and FP32 SConv state", () => {
  const model = findModel("inkling-2-mini");
  const res = calculator.calculate(
    model,
    {
      tokens: 2048,
      sequences: 1,
      tensorParallel: 1,
      precision: "bf16_fp16",
      includeSconvState: true,
    },
    options,
  );
  const globalKv = 2048 * 8 * 8 * 2 * 128 * 2;
  const swaKv = 1024 * 40 * 8 * 2 * 128 * 2;
  const sconvBytes = 48 * 3 * (2 * 8 * 128 + 2 * 2304) * 4;
  assert.equal(res.totalBytes, globalKv + swaKv + sconvBytes);

  const componentLabels = res.elementPlan.components.map(([name]) => name);
  assert.ok(!componentLabels.includes("Draft layers included"));
  assert.ok(!componentLabels.includes("Draft global-attention layers"));
  assert.ok(!componentLabels.includes("Draft sliding-window layers"));

  const withDraftFlag = calculator.calculate(
    model,
    {
      tokens: 2048,
      sequences: 1,
      tensorParallel: 1,
      precision: "bf16_fp16",
      includeSconvState: true,
      includeDraftKvCache: true,
    },
    options,
  );
  assert.equal(withDraftFlag.totalBytes, res.totalBytes);
});

test("DeepSeek-V4.1-Flash-1214 matches DeepSeek-V4.1-Flash-1017 cache bytes", () => {
  const m1017 = findModel("deepseek-v4.1-flash-1017");
  const m1214 = findModel("deepseek-v4.1-flash-1214");
  const input = { tokens: 1024, sequences: 1, tensorParallel: 1 };
  assert.equal(
    calculator.calculate(m1214, input, options).totalBytes,
    calculator.calculate(m1017, input, options).totalBytes,
  );
});

test("CellGemma-E4B alias matches Gemma-4-E4B and dots.scribe text decoders compute GQA KV", () => {
  const gemma = findModel("gemma-4-e4b");
  const cellgemma = findModel("google/cellgemma-e4b");
  const input = { tokens: 1024, sequences: 1, tensorParallel: 1, precision: "bf16_fp16" };
  assert.equal(
    calculator.calculate(cellgemma, input, options).totalBytes,
    calculator.calculate(gemma, input, options).totalBytes,
  );

  const scribe = findModel("dots-scribe-text-decoder");
  assert.equal(
    calculator.calculate(scribe, input, options).totalBytes,
    1024 * 48 * 2 * 4 * 128 * 2,
  );

  const scribeMini = findModel("dots-scribe-mini-text-decoder");
  assert.equal(
    calculator.calculate(scribeMini, input, options).totalBytes,
    1024 * 28 * 2 * 8 * 128 * 2,
  );
});
