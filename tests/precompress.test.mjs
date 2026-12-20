import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { brotliDecompressSync, gunzipSync } from 'node:zlib';

const script = fileURLToPath(new URL('../scripts/precompress.sh', import.meta.url));

function fixture(t) {
  const cwd = mkdtempSync(join(tmpdir(), 'kv-precompress-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  return cwd;
}

test('compresses nested assets in public while preserving originals and skipping binary media', t => {
  const cwd = fixture(t);
  const dir = join(cwd, 'public', 'data');
  mkdirSync(dir, { recursive: true });
  const path = join(dir, 'curves.json');
  const data = Buffer.from(JSON.stringify({ values: Array(1000).fill(0.75) }));
  writeFileSync(path, data);
  writeFileSync(join(dir, 'image.webp'), data);
  execFileSync('bash', [script], { cwd });

  assert.deepEqual(readFileSync(path), data);
  for (const [suffix, decode] of [['.br', brotliDecompressSync], ['.gz', gunzipSync]]) {
    const compressed = readFileSync(path + suffix);
    assert.ok(compressed.length < data.length);
    assert.deepEqual(decode(compressed), data);
    assert.ok(Math.abs(statSync(path + suffix).mtimeMs - statSync(path).mtimeMs) < 2);
    assert.ok(!existsSync(join(dir, 'image.webp' + suffix)));
  }
});

test('rebuilds replace outdated variants and drop ones that no longer save space', t => {
  const dir = fixture(t);
  const path = join(dir, 'index.html');
  for (const text of ['first'.repeat(500), 'second'.repeat(500)]) {
    writeFileSync(path, text);
    execFileSync('bash', [script, dir]);
    assert.equal(brotliDecompressSync(readFileSync(path + '.br')).toString(), text);
    assert.equal(gunzipSync(readFileSync(path + '.gz')).toString(), text);
    assert.ok(!existsSync(path + '.br.gz'));
    assert.ok(!existsSync(path + '.gz.br'));
  }
  writeFileSync(path, 'x');
  execFileSync('bash', [script, dir]);
  assert.ok(!existsSync(path + '.br'));
  assert.ok(!existsSync(path + '.gz'));
  assert.equal(readFileSync(path, 'utf8'), 'x');
});

test('deployment preserves shared files, rolls over releases and leaves a failed build offline', t => {
  const cwd = fixture(t);
  const releases = join(cwd, 'releases');
  const shared = join(cwd, 'shared');
  for (const dir of [releases, join(shared, 'repo'), join(shared, '.well-known'), join(cwd, 'config/_default')]) {
    mkdirSync(dir, { recursive: true });
  }
  writeFileSync(join(cwd, 'config/_default/hugo.yaml'), '');
  writeFileSync(join(shared, 'repo/index.html'), 'archive');
  writeFileSync(join(cwd, 'hugo'), `#!/usr/bin/env bash
set -eu
[[ "$3" == --destination ]]
for page in index.html blog/index.html tools/kv-cache-hit-rate-simulator/index.html; do
  mkdir -p "$4/$(dirname "$page")"
  printf '%s' "$VERSION" > "$4/$page"
done
`, { mode: 0o755 });
  const deploy = version => execFileSync('bash', [join(dirname(script), 'deploy.sh')], {
    cwd, stdio: 'pipe',
    env: { ...process.env, PATH: cwd + ':' + process.env.PATH, VERSION: version,
      KVCACHE_RELEASES: releases, KVCACHE_SHARED: shared },
  });
  const current = join(releases, 'current');
  const readVersion = link => readFileSync(join(link, 'index.html'), 'utf8');
  deploy('a'.repeat(500));
  const first = realpathSync(current);
  deploy('b'.repeat(500));
  assert.throws(() => deploy(''));
  assert.equal(readVersion(current), 'b'.repeat(500));
  assert.equal(readVersion(join(releases, 'previous')), 'a'.repeat(500));
  deploy('c'.repeat(500));
  assert.equal(readVersion(current), 'c'.repeat(500));
  assert.equal(readVersion(join(releases, 'previous')), 'b'.repeat(500));
  assert.ok(!existsSync(first));
  assert.equal(readVersion(join(current, 'repo')), 'archive');
  assert.equal(realpathSync(join(current, '.well-known')), join(shared, '.well-known'));
});
