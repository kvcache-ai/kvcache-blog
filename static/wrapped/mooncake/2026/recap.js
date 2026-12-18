import { people, recap } from './recap-data.js';

function hashName(name) {
  let hash = 0;
  for (const letter of name.toLowerCase()) hash = (31 * hash + letter.charCodeAt(0)) >>> 0;
  return hash;
}

// Top-level directories in kvcache-ai/Mooncake, main tree 341d4efa (2026-12-18).
const mixedNuts = {
  dirs: ['.claude', '.claude-plugin', '.devcontainer', 'FAST25-release', 'benchmarks',
    'extern', 'monitoring', 'mooncake-common', 'mooncake-rl'],
  flavor: ['Mixed nuts', '五仁'], title: ['Lunar Explorer', '月球探索者'],
};
const pineapple = {
  flavor: ['Pineapple mooncake', '凤梨月饼'], title: ['Lunar Explorer', '月球探索者'],
};
const recipes = [
  {
    dirs: ['.github', 'cmake', 'docker', 'scripts'],
    flavor: ['Black sesame', '黑芝麻'], title: ['Launch Engineer', '发射工程师'],
  },
  {
    dirs: ['docs', 'image'],
    flavor: ['Yunnan ham', '云腿'], title: ['Lunar Librarian', '月球图书管理员'],
  },
  {
    dirs: ['mooncake-conductor', 'mooncake-p2p-store', 'mooncake-reshard'],
    flavor: ['Snow skin', '冰皮'], title: ['Orbit Coordinator', '轨道调度师'],
  },
  {
    dirs: ['mooncake-ep', 'mooncake-pg'],
    flavor: ['Coconut cream', '奶油椰蓉'], title: ['Signal Master', '星际通信师'],
  },
  {
    dirs: ['mooncake-integration', 'mooncake-wheel', 'python'],
    flavor: ['Molten custard', '流心奶黄'], title: ['Galaxy Bridge Builder', '星际架桥师'],
  },
  {
    dirs: ['mooncake-store-rs', 'mooncake-store'],
    flavor: ['Lotus & egg yolk', '莲蓉蛋黄'], title: ['Cache Architect', '缓存建筑师'],
  },
  {
    dirs: ['mooncake-transfer-engine'],
    flavor: ['Rose & red bean', '玫瑰豆沙'], title: ['Photon Courier', '光速搬运工'],
  },
  mixedNuts,
];
const byDirectory = new Map(recipes.flatMap(recipe => recipe.dirs.map(dir => [dir, recipe])));

// Keep these modules visible alongside the four busiest community directories.
const communityModules = new Map([
  ['mooncake-ep', 'Mooncake EP'],
  ['mooncake-pg', 'Mooncake PG'],
  ['mooncake-reshard', 'Mooncake Reshard'],
  ['mooncake-store-rs', 'Mooncake Store RS'],
]);

function areaName(dir, community = false) {
  if (community && communityModules.has(dir)) return communityModules.get(dir);
  const names = { 'mooncake-store': 'Mooncake Store', 'mooncake-store-rs': 'Store (Rust)',
    'mooncake-p2p-store': 'P2P Store', 'mooncake-ep': 'EP', 'mooncake-pg': 'PG', 'mooncake-rl': 'RL',
    docs: 'Documentation', cmake: 'CMake', '.github': 'GitHub Actions' };
  return names[dir] ?? dir.replace(/^mooncake-/, '').replaceAll('-', ' ').replace(/\b\w/g, c => c.toUpperCase());
}

export const profiles = Object.values(people);
export const featured = people[recap.featured];
export const cutoff = recap.cutoff;

export function formatDate(value, language, dateStyle = 'long') {
  return new Intl.DateTimeFormat(language, { dateStyle, timeZone: 'UTC' }).format(new Date(value));
}

export function getRecap(login) {
  const profile = login && Object.hasOwn(people, login.toLowerCase()) ? people[login.toLowerCase()] : null;
  const data = profile || recap.community;
  const community = !profile;
  const merged = data.months.reduce((total, value) => total + value, 0);
  const active = data.months.filter(Boolean).length;
  const [topDirectory] = data.directories[0] || [];
  const recipe = byDirectory.get(topDirectory) || pineapple;
  const topic = { ...recipe, name: topDirectory && areaName(topDirectory) };
  const titles = community ? [['One Mooncake', '共建一轮明月']] : [topic.title];
  if (!community) {
    if (data.reviewed >= 50 && data.reviewed >= 2 * merged) titles.push(['Human CI', '人形 CI']);
    if (active === 12) titles.push(['Never Evicted', '永不淘汰']);
    if (data.mentees >= 10) titles.push(['First Landing Guide', '新人导师']);
  }
  const areas = data.directories
    .filter(([directory], index) => !community || index < 4 || communityModules.has(directory))
    .map(([directory, count]) => [areaName(directory, community), count]);
  const unassigned = merged - areas.reduce((total, [, count]) => total + count, 0);
  if (unassigned) areas.push([community ? ['Other', '其他'] : ['Repository root', '仓库根目录'], unassigned]);
  if (!community && areas.length > 5) {
    const rest = areas.splice(4);
    areas.push([['Other', '其他'], rest.reduce((total, [, count]) => total + count, 0)]);
  }
  return {
    ...data, community, merged, active, topic, areas, titles: titles.slice(0, 3), cutoff,
    releaseTimeline: recap.community.releaseTimeline,
    seed: hashName(data.login),
    peak: data.months.indexOf(Math.max(...data.months)),
    flavor: recipe.flavor,
    noMerges: community && Boolean(login),
  };
}

export function chapters(data, t) {
  const { login, topic, merged, reviewed, active, peak, months, firstPR, community } = data;
  const title = pair => t(...pair);
  const locale = t('en-US', 'zh-CN');
  const count = number => number.toLocaleString(locale);
  const date = value => formatDate(value, locale);
  const month = index => new Intl.DateTimeFormat(locale, { month: 'long', timeZone: 'UTC' })
    .format(Date.UTC(2026, index, 1));
  const result = [];
  function add(scene, label, headline, description, metrics = [], detail = '', links = []) {
    result.push({ scene, label, headline, description, metrics, detail, links });
  }

  if (community) {
    add('landing', t('Mooncake community', 'Mooncake 社区'), t('One shared *orbit.*', '同一条*轨道*'),
      data.noMerges
        ? t('This username has no PRs merged in the snapshot. Explore the community recap.', '该用户名在本次快照中没有合入记录，一起看看社区年度回顾。')
        : t('Here’s what the Mooncake community built together in 2026.', '回顾 Mooncake 社区在 2026 年共同完成的工作。'),
      [[count(data.contributors), t('contributors', '贡献者')], [count(data.newcomers), t('first-time contributors', '首次合入的贡献者')]]);
  } else {
    add('landing', t('Your year in Mooncake', '你与 Mooncake 的这一年'), t('Hello, *@' + login + '.*', '你好，*@' + login + '*'),
      t('Let’s go back to where your 2026 story began.', '让我们回到 2026 年故事开始的地方。'));
    const submitted = data.firstSubmitted;
    const samePR = submitted.number === firstPR.number;
    const links = [{ url: firstPR.url, label: 'PR #' + firstPR.number }];
    if (!samePR) links.push({ url: submitted.url, label: t('First PR submitted · #' + submitted.number, '历史首个提交 · #' + submitted.number) });
    add('firstPR', t('Your first merged PR of 2026', '你在 2026 年合入的首个 PR'), firstPR.title,
      t('Merged on ' + date(firstPR.mergedAt), date(firstPR.mergedAt) + ' 合入'), [],
      samePR
        ? t('This was also your first PR in Mooncake, opened on ' + date(submitted.createdAt) + '.',
          '这也是你在 Mooncake 提交的首个 PR，提交于 ' + date(submitted.createdAt) + '。')
        : t('You opened your first Mooncake PR on ' + date(submitted.createdAt) + '.',
          '你在 Mooncake 的首个 PR 提交于 ' + date(submitted.createdAt) + '。'),
      links);
  }

  const prCount = n => count(n) + (n === 1 ? ' PR' : ' PRs');
  add('blocks', t('The blocks you built', '你构建的缓存世界'),
    t(prCount(merged) + ' *merged.*', count(merged) + ' 个 PR *已合入*'),
    t(community ? 'Each block carries a change from the community into Mooncake.' : 'You added new paths through the code and cleared out old ones.',
      community ? '这些发光的方块，带着大家的改动进入了 Mooncake。' : '你为代码开辟了新路径，也让一些旧代码光荣退休。'),
    [['+' + count(data.added), t('lines added', '新增行数')], ['−' + count(data.removed), t('lines removed', '删减行数')]],
    data.percentile < 100 ? t('Top ' + data.percentile + '% by merged PRs', '按合入 PR 数量排名前 ' + data.percentile + '%') : '');

  if (topic.name) {
    add('dna', t('Mooncake DNA', '技术 DNA'), '*' + topic.name + '*',
      t(community ? 'This directory had the most merged PRs.' : 'This is where you landed the most PRs.',
        community ? '这里汇聚了最多合入的 PR。' : '这是你今年合入 PR 最多的模块。'),
      [], t('Each PR counts once, toward the top-level directory with the most changed lines.',
        '每个 PR 只计一次，归到改动行数最多的一级目录。'));
  }

  add('orbit', t('A year in orbit', '年度轨道'), t('*' + month(peak) + '* lit up.', '*' + month(peak) + '*，最闪耀'),
    t('The busiest month saw ' + prCount(months[peak]) + ' merged.', '这个月，共合入 ' + count(months[peak]) + ' 个 PR。'),
    [[active + '/12', t('active months', '活跃月份')], [count(months[peak]), t('monthly peak', '单月峰值')]]);

  if (community && data.ecosystem.length) {
    const projectCount = data.ecosystem.length;
    add('ecosystem', t('Across the ecosystem', '生态连接'), t('Connected *worlds.*', '相连的*星球*'),
      t('Select a planet to explore ' + projectCount + ' of Mooncake’s 2026 ecosystem milestones.',
        '点击星球，了解 Mooncake 在 2026 年的 ' + projectCount + ' 个生态里程碑。'), [], '',
      data.ecosystem.map(item => ({ url: item.url, label: item.name, description: date(item.date) + ' · ' + title(item.description) })));
  } else if (!community && data.peers.length) {
    add('network', t('Zero-copy friendship', '零拷贝的友谊'), t('You and *@' + data.peers[0] + '*', '你和 *@' + data.peers[0] + '*'),
      t('Your closest collaborator reviewed ' + prCount(data.buddyCount) + ' you authored.',
        '这位最常合作的伙伴评审了你的 ' + count(data.buddyCount) + ' 个 PR。'),
      [[count(data.partners), t('collaborators', '合作伙伴')], [count(data.buddyCount), t('PRs together', '共同参与的 PR')]]);
  }

  if (!community && (reviewed || data.issues)) {
    const headline = reviewed
      ? t(prCount(reviewed) + ' *reviewed.*', '评审了 *' + count(reviewed) + '* 个 PR')
      : t(count(data.issues) + ' issues *discussed.*', '参与了 *' + count(data.issues) + '* 个 Issue 的讨论');
    const description = data.mentees
      ? t('You reviewed the first Mooncake PR of ' + count(data.mentees) + (data.mentees === 1 ? ' newcomer.' : ' newcomers.'),
        '你评审了 ' + count(data.mentees) + ' 位新贡献者在 Mooncake 提交的首个 PR。')
      : reviewed ? t('These reviews covered PRs that landed on main.', '这些评审覆盖了合入 main 的 PR。')
        : t('This includes issues you opened or commented on.', '这包括你新建或发表评论的 Issue。');
    const metrics = reviewed ? [[count(data.issues), t('issues discussed', '参与讨论的 Issue')]] : [];
    add('review', t('Reviews and discussions', '评审与讨论'), headline, description, metrics);
  }

  const journeyLabel = t('From idea to release', '从想法到发布');
  if (community) {
    add('journey', journeyLabel,
      t(count(data.releases) + ' mainline *releases.*', count(data.releases) + ' 个*主线正式版*'),
      t('Select a version to read its release notes.', '点击版本号查看发布说明。'));
  } else {
    const journeyLinks = data.releaseTimeline
      .filter(({ tag }) => data.releaseTags.includes(tag))
      .map(({ tag, url }) => ({ label: tag, url }));
    add('journey', journeyLabel,
      data.releases ? t('Ready for *liftoff.*', '准备*升空*') : t('Change *merged.*', '改动*已合入*'),
      data.releases
        ? t('Your ' + (merged === 1 ? 'PR' : 'PRs') + ' shipped in ' + count(data.releases) +
          (data.releases === 1 ? ' mainline release.' : ' mainline releases.'),
          '今年，你的 PR 参与了 ' + count(data.releases) + ' 次主线版本发布。')
        : t('Your changes are waiting for their first mainline release.', '你的 PR 已合入，尚未随主线正式版发布。'),
      [], '', journeyLinks);

    const reason = topic.name
      ? t('You merged ' + prCount(data.directories[0][1]) + ' in ' + topic.name + '.', '你的 ' + count(merged) + ' 次合入中，有 ' + count(data.directories[0][1]) + ' 次在 ' + topic.name + '。')
      : t('Your changes landed at the root of the project.', '你的改动落在了项目根目录。');
    add('identity', t('Your 2026 title', '年度称号'), '*' + title(data.titles[0]) + '*', reason, [], data.titles.slice(1).map(title).join('   ✦   '));
  }

  add('cake', t('Fresh from the oven', '新鲜出炉'), '*' + title(data.flavor) + '*',
    community ? t('This mooncake bears the seal of the Mooncake community.', '这枚月饼中央，刻着 Mooncake 社区的共同印记。')
      : t('Baked for @' + login + ', with your own seal at the center.', '这枚月饼中央，刻着 @' + login + ' 的专属印记。'));
  add('poster', t('Mooncake Wrapped 2026', '2026 · Mooncake 年度回顾'), t('Take it *home.*', '收下这枚*月饼*'),
    t('Choose a shape and save your keepsake.', '选择海报尺寸，保存这份年度纪念。'));
  return result;
}
