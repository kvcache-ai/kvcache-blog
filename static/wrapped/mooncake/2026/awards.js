import { people } from './recap-data.js';

const rarities = [
  { name: ['Common', '普通'], color: '#CBD5E1' },
  { name: ['Rare', '稀有'], color: '#C4A1FF' },
  { name: ['Legendary', '传说'], color: '#FFD78A' },
];

const milestones = [
  {
    metric: 'reviewed', thresholds: [5, 20, 50],
    names: [['Eagle Eye', '火眼金睛'], ['Code Gatekeeper', '代码守门人'], ['Human CI', '人形 CI']],
    detail: (n, min) => [`Reviewed ${n} PRs · Minimum ${min}`, `评审了 ${n} 个 PR · 至少 ${min} 个`],
  },
  {
    metric: 'maxNetRemoved', thresholds: [50, 200, 1000],
    names: [['Code Gardener', '代码修剪师'], ['Less Is More', '代码减法家'], ['Occam’s Razor', '奥卡姆剃刀']],
    detail: (n, min) => [`Net ${n} lines removed in one PR · Minimum ${min}`, `单个 PR 最多净删除 ${n} 行 · 至少 ${min} 行`],
  },
  {
    metric: 'merged', thresholds: [5, 25, 50],
    names: [['Lunar Builder', '月面建设者'], ['Lunar Engineer', '月球工程师'], ['Lunar Legend', '登月传奇']],
    detail: (n, min) => [`${n} PRs merged · Minimum ${min}`, `合入了 ${n} 个 PR · 至少 ${min} 个`],
  },
  {
    metric: 'active', thresholds: [6, 9, 12],
    names: [['Half-Year Companion', '半载同行'], ['Orbit Resident', '常驻轨道'], ['Never Evicted', '永不淘汰']],
    detail: (n, min) => [`PRs merged in ${n} months · Minimum ${min}`, `累计 ${n} 个月有 PR 合入 · 至少 ${min} 个月`],
  },
  {
    metric: 'maxReviewers', thresholds: [4, 5, 6],
    names: [['Gravity Rising', '引力初现'], ['Surrounded by Stars', '众星环绕'], ['Center of Gravity', '引力中心']],
    detail: (n, min) => [`${n} distinct reviewers on one PR · Minimum ${min}`, `单个 PR 最多有 ${n} 人评审 · 至少 ${min} 人`],
  },
  {
    metric: 'releases', thresholds: [2, 4, 6],
    names: [['Ready for Liftoff', '随版升空'], ['Release Regular', '版本常客'], ['Mission Complete', '全勤宇航员']],
    detail: (n, min) => [`Contributed to ${n} mainline releases · Minimum ${min}`, `参与了 ${n} 个主线正式版 · 至少 ${min} 个`],
  },
  {
    metric: 'added', thresholds: [1000, 5000, 20000],
    names: [['Thousand-Line Scribe', '千行执笔人'], ['Star Cartographer', '星图绘制师'], ['Galaxy Creator', '银河缔造者']],
    detail: (n, min) => [`${n} lines added in merged PRs · Minimum ${min}`, `合入的 PR 共新增 ${n} 行 · 至少 ${min} 行`],
  },
];

const independent = [
  {
    name: ['Galaxy Hopper', '跨星系旅行者'],
    earned: p => p.directories.length >= 5,
    detail: p => [`PRs merged across ${p.directories.length} modules · Minimum 5`,
      `合入 PR 覆盖至少 5 个模块 · 你覆盖了 ${p.directories.length} 个`],
  },
  {
    name: ['One True Module', '一往情深'],
    earned: p => p.directories[0]?.[1] >= 5 && p.directories[0][1] === p.months.reduce((n, m) => n + m, 0),
    detail: p => [`At least 5 PRs, all in one module · All ${p.merged} in ${p.topic.name}`,
      `至少合入 5 个 PR，全部集中在同一模块 · 你的 ${p.merged} 个 PR 都在 ${p.topic.name}`],
  },
  {
    name: ['First Moon Landing', '初次登月'],
    earned: p => p.firstMainMergeThisYear,
    detail: p => [`Your first merge into main was in 2026 · PR #${p.firstPR.number}`,
      `2026 年首次有 PR 合入主线 · PR #${p.firstPR.number}`],
  },
  {
    name: ['Cosmic Speaker', '星际发言人'],
    earned: p => p.issues >= 10,
    detail: p => [`Opened or discussed ${p.issues} issues · Minimum 10`,
      `创建或参与讨论至少 10 个 Issue · 你参与了 ${p.issues} 个`],
  },
  {
    name: ['New Year Moonkeeper', '跨年守月人'],
    earned: p => Boolean(p.carryoverPR),
    detail: p => [`PR #${p.carryoverPR} was opened in 2025 and merged in 2026`,
      `PR #${p.carryoverPR} 在 2025 年提交，2026 年合入`],
  },
  {
    name: ['Cache Hit', '缓存命中'],
    earned: p => Boolean(p.firstSubmitted.mergedAt),
    detail: p => [`Your first submission, PR #${p.firstSubmitted.number}, was merged`,
      `历史首次提交的 PR #${p.firstSubmitted.number} 成功合入`],
  },
];

// Independent titles use the number of recipients in the full snapshot.
const profiles = Object.values(people);
for (const rule of independent) {
  const count = profiles.filter(rule.earned).length;
  rule.tier = count <= 10 ? 2 : count <= 40 ? 1 : 0;
}

export function getAwards(profile) {
  const awards = [];
  for (const { metric, thresholds, names, detail } of milestones) {
    const value = profile[metric];
    const tier = thresholds.findLastIndex(min => value >= min);
    if (tier < 0) continue;
    const min = thresholds[tier].toLocaleString('en-US');
    const actual = value.toLocaleString('en-US');
    awards.push({ name: names[tier], tier, detail: detail(actual, min) });
  }
  for (const rule of independent) {
    if (rule.earned(profile)) awards.push({ name: rule.name, tier: rule.tier, detail: rule.detail(profile) });
  }
  return awards.sort((a, b) => b.tier - a.tier).map(a => ({ ...a, rarity: rarities[a.tier] }));
}
