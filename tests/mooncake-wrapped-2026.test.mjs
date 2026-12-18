import assert from 'node:assert/strict';
import test from 'node:test';
import { getAwards } from '../static/wrapped/mooncake/2026/awards.js';
import { getRecap, profiles } from '../static/wrapped/mooncake/2026/recap.js';

const base = { directories: [], firstSubmitted: {}, months: [] };

test('each milestone awards only the highest tier reached, including exact thresholds', () => {
  for (const [metric, thresholds] of Object.entries({
    reviewed: [5, 20, 50], maxNetRemoved: [50, 200, 1000], merged: [5, 25, 50],
    active: [6, 9, 12], maxReviewers: [4, 5, 6], releases: [2, 4, 6], added: [1000, 5000, 20000],
  })) {
    const tiers = value => getAwards({ ...base, [metric]: value }).map(a => a.tier);
    thresholds.forEach((value, i) => {
      assert.deepEqual(tiers(value - 1), i ? [i - 1] : [], metric);
      assert.deepEqual(tiers(value), [i], metric);
    });
  }
});

test('independent awards distinguish the first submission from the first mainline merge', () => {
  const names = fields => getAwards({ ...base, ...fields }).map(a => a.name[1]);
  assert.deepEqual(names({ firstMainMergeThisYear: true, firstPR: { number: 10 } }), ['初次登月']);
  assert.deepEqual(names({ firstSubmitted: { number: 3, mergedAt: '2025-06-10' } }), ['缓存命中']);
  assert.deepEqual(names({ carryoverPR: 12 }), ['跨年守月人']);
  assert.deepEqual(names({ issues: 10 }), ['星际发言人']);
  assert.deepEqual(names({ directories: ['a', 'b', 'c', 'd', 'e'].map(d => [d, 1]) }), ['跨星系旅行者']);
  const single = { directories: [['docs', 5]], topic: { name: 'Documentation' } };
  assert.ok(names({ ...single, merged: 5, months: [5] }).includes('一往情深'));
  assert.ok(!names({ ...single, merged: 6, months: [6] }).includes('一往情深'));
});

test('personal awards are bilingual and ordered by rarity, community keeps its own title', () => {
  for (const { login } of profiles) {
    const { awards } = getRecap(login);
    for (const [i, award] of awards.entries()) {
      if (i) assert.ok(awards[i - 1].tier >= award.tier);
      for (const field of [award.name, award.rarity.name, award.detail]) {
        assert.equal(field.length, 2);
        for (const text of field) assert.doesNotMatch(text, /undefined|NaN/);
      }
    }
  }
  assert.deepEqual(getRecap().awards, []);
  assert.equal(getRecap().mainTitle[1], '共建一轮明月');
});
