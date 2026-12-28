import test from 'node:test';
import assert from 'node:assert/strict';
import { NamEngine } from 'neural-amp-modeler-wasm';
import { makeProbe, measure, rate, keys } from './probes.ts';
import { rank } from './rank.ts';
import { candidates, checkCapture, limit } from './capture.ts';
import { analyze } from './render.ts';

const input = makeProbe();
const reference = measure(input);

test('a duplicate and a failed measurement leave the last slot for the next capture', () => {
  const seen = new Set(Array.from({ length: limit - 1 }, (_, i) => String(i)));
  const attempted = [];
  for (const { source } of candidates(['0', 'invalid', 'new', 'extra'], seen)) {
    attempted.push(source);
    if (source !== 'invalid') seen.add(source);
  }
  assert.deepEqual(attempted, ['0', 'invalid', 'new']);
  assert.equal(seen.size, limit);
});

test('a huge selection is bounded and survives clearing the picker', () => {
  const files = { length: 1_000_000, 0: 'first', 1: 'second', get [limit]() { assert.fail(); } };
  const jobs = candidates(files, new Set());
  assert.equal(jobs.next().value.source, 'first');
  delete files[1];
  const rest = [...jobs];
  assert.equal(rest[0].source, 'second');
  assert.equal(rest.length, limit - 1);
});

function waveNet(channels) {
  const layer = {
    input_size: 1, condition_size: 1, channels, bottleneck: channels,
    head: { kernel_size: 16, out_channels: 1, bias: true },
    kernel_sizes: [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6],
    dilations: [1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239],
  };
  return {
    architecture: 'WaveNet', config: { layers: [layer] },
    weights: Array(channels === 3 ? 1871 : 12146).fill(0),
  };
}

test('both A2 sizes can inherit 48 kHz, but an explicit conflicting rate is rejected', () => {
  for (const n of [3, 8]) {
    const shape = waveNet(n);
    assert.throws(() => checkCapture(JSON.stringify(shape)), /48 kHz/);
    assert.equal(checkCapture(JSON.stringify({ sample_rate: 48000, ...shape })), 'NAM');
  }
  const submodels = [{ max_value: 0.5, model: waveNet(3) }, { max_value: 1, model: waveNet(8) }];
  const trial = (tiers = submodels) => checkCapture(JSON.stringify({
    sample_rate: 48000, architecture: 'SlimmableContainer', config: { submodels: tiers },
  }));
  assert.equal(trial(), 'NAM');
  const [lite, full] = submodels;
  assert.throws(() => trial([{ ...lite, max_value: 0.75 }, full]), /Lite or Full/);
  assert.throws(() => trial([{ ...lite, model: full.model }, { ...full, model: lite.model }]), /Lite or Full/);
  for (const { model } of submodels) {
    model.sample_rate = 44100;
    assert.throws(trial, /48 kHz/);
    model.sample_rate = 48000;
  }
  submodels[1].model.config.layers[0].dilations[22] = 4096;
  assert.throws(trial, /Lite or Full/);
});

test('offline nodes close once on disposal reply, failure or silence, even after a timeout', { timeout: 3000 }, async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const previous = { window: globalThis.window, offline: globalThis.OfflineAudioContext };
  globalThis.window = { isSecureContext: true, setTimeout, clearTimeout };
  globalThis.OfflineAudioContext = class {
    createBufferSource() { return { connect: node => node, start() {} }; }
    createBuffer() { return { getChannelData: () => new Float32Array(input.length) }; }
    async startRendering() { return { getChannelData: () => input }; }
  };
  t.after(() => {
    globalThis.window = previous.window;
    globalThis.OfflineAudioContext = previous.offline;
  });
  const json = JSON.stringify({ sample_rate: rate, ...waveNet(3) });
  const run = () => analyze(json, 'test', false, new Set());
  const attach = t.mock.method(NamEngine, 'attach');
  for (const mode of ['reply', 'failure', 'silence', 'late node', 'stalled load']) {
    const started = Promise.withResolvers();
    const pending = Promise.withResolvers();
    const reply = Promise.withResolvers();
    const calls = { disconnect: 0, dispose: 0, close: 0 };
    const node = {
      async setNormalize() {},
      async loadModel() {
        started.resolve();
        if (mode === 'stalled load') return pending.promise;
        if (mode === 'failure') throw new Error('Bad model');
        return { sampleRate: rate };
      },
      connect() {},
      disconnect() { calls.disconnect++; },
      dispose() { calls.dispose++; return reply.promise; },
      port: { onmessage() {}, close() { calls.close++; } },
    };
    attach.mock.mockImplementation(async () => ({
      async createNode() {
        if (mode !== 'late node') return node;
        started.resolve();
        return pending.promise;
      },
    }));
    const timeout = mode === 'late node' || mode === 'stalled load';
    const done = timeout ? assert.rejects(run(), /timed out/)
      : mode === 'failure' ? assert.rejects(run(), /Bad model/) : run();
    await started.promise;
    if (timeout) t.mock.timers.tick(20000);
    await done;
    if (mode === 'late node') {
      pending.resolve(node);
      await new Promise(resolve => setImmediate(resolve));
    }
    if (mode === 'reply') reply.resolve();
    if (mode === 'failure') reply.reject(new Error('Context closed'));
    await Promise.resolve();
    assert.equal(calls.close, Number(mode === 'reply' || mode === 'failure'));
    t.mock.timers.tick(1000);
    assert.equal(calls.close, 1);
    reply.resolve();
    await Promise.resolve();
    assert.equal(node.port.onmessage, null);
    assert.deepEqual(calls, { disconnect: 1, dispose: 1, close: 1 });
  }
});

test('a matching weight count cannot hide a different history or channel layout', () => {
  for (const change of [
    layer => { layer.dilations[0] = 4096; },
    layer => { layer.kernel_sizes[14] = 16; },
    layer => { layer.head.kernel_size = 32; },
    layer => { layer.head.out_channels = 2; },
    layer => { layer.channels = 3; },
    layer => { layer.bottleneck = 3; },
    layer => { layer.condition_size = 2; },
    layer => { layer.input_size = 2; },
    (_, layers) => layers.push(layers[0]),
  ]) {
    const model = { sample_rate: 48000, ...waveNet(8) };
    change(model.config.layers[0], model.config.layers);
    assert.throws(() => checkCapture(JSON.stringify(model)), /Lite or Full/);
  }
});

function near(actual, expected) {
  assert.ok(Math.abs(actual - expected) < 0.001, `${actual} ≠ ${expected}`);
}

test('pairs differ by exactly 18 dB and a linear gain with DC preserves all four traits', () => {
  const peak = clip => clip.reduce((p, x) => Math.max(p, Math.abs(x)), 0);
  const slot = 0.64 * rate;
  near(20 * Math.log10(peak(input.slice(0, slot))), -30);
  near(20 * Math.log10(peak(input.slice(slot, 2 * slot))), -12);
  near(reference.scores.attack, 6.0014);
  for (const k of ['compression', 'cleanup', 'bass']) near(reference.scores[k], 0);
  const shifted = measure(input.map(x => 2 * x + 0.1));
  for (const k of keys) near(shifted.scores[k], reference.scores[k]);
  assert.equal(shifted.plucks.length, slot * 2);
  assert.ok(peak(shifted.plucks) <= 0.400001);
  near(peak(shifted.plucks.slice(slot)) / peak(shifted.plucks.slice(0, slot)), 10 ** (18 / 20));
});

test('saturation softens the attack, reduces level differences and cleans up at low drive', () => {
  const { scores } = measure(input.map(x => Math.tanh(x * 12)));
  assert.ok(scores.attack < reference.scores.attack - 3);
  assert.ok(scores.compression > 3);
  assert.ok(scores.cleanup > 20);
  near(scores.bass, 0);
});

test('a one-pole filter gives the expected independent bass ratio', () => {
  let prev = 0;
  const a = 0.99;
  const lowpass = input.map(x => prev = (1 - a) * x + a * prev);
  const response = hz => (1 - a) / Math.sqrt(1 + a * a - 2 * a * Math.cos(2 * Math.PI * hz / rate));
  near(measure(lowpass).scores.bass, 20 * Math.log10(response(55) / response(220)));
});

test('silent, truncated or non-finite output never gets a score', () => {
  assert.throws(() => measure(new Float32Array(input.length)), /quiet/);
  assert.throws(() => measure(input.slice(1)), /incomplete/);
  const invalid = input.slice();
  invalid[0] = NaN;
  assert.throws(() => measure(invalid), /invalid/);
});

test('the pin limits direction and ranks by the remaining three traits', () => {
  const row = (name, attack, bass) => ({ name, scores: { attack, compression: 1, cleanup: 0, bass } });
  const pin = row('Clean', 0, 3);
  const rows = [pin, row('Gold', 6, 8), row('Gold II', 1, 3), row('Red', -2, 1), row('Blue', 0.01, 3)];
  const names = items => items.map(r => r.name);
  assert.deepEqual(names(rank(rows, ' goLD ', 'attack', true)), ['Gold', 'Gold II']);
  assert.deepEqual(names(rank(rows, '', 'attack', true, pin)), ['Gold II', 'Gold']);
  assert.deepEqual(names(rank(rows, '', 'attack', false, pin)), ['Red']);
  assert.deepEqual(names(rank(rows, 'red', 'attack', true, pin)), []);
  assert.equal(rows[0], pin);
});
