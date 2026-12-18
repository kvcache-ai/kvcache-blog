// Fictional fixtures for this preview. No GitHub profile or activity is fetched.
export const profiles = [
  { login: 'luna-dev', name: 'Luna Chen', role: ['Developer', '开发者'], avatar: 'luna.svg' },
  { login: 'orbit-cat', name: 'Orbit Cat', role: ['Reviewer', '评审者'], avatar: 'orbit.svg' },
  { login: 'nova-io', name: 'Nova Ray', role: ['First contribution', '首次贡献'], avatar: 'nova.svg' },
];

export function hashName(name) {
  let hash = 0;
  for (const letter of name.toLowerCase()) hash = (31 * hash + letter.charCodeAt(0)) >>> 0;
  return hash;
}

// Top-level directories in kvcache-ai/Mooncake, main tree 341d4efa (2026-12-18).
const other = {
  dirs: ['.claude', '.claude-plugin', '.devcontainer', 'FAST25-release', 'benchmarks',
    'extern', 'monitoring', 'mooncake-common', 'mooncake-rl'],
  flavor: ['Mixed nuts', '五仁'], title: ['Lunar Explorer', '月球探索者'],
  work: ['Update the example configuration', '更新示例配置'],
};
const recipes = [
  {
    dirs: ['.github', 'cmake', 'docker', 'scripts'],
    flavor: ['Black sesame', '黑芝麻'], title: ['Launch Engineer', '发射工程师'],
    work: ['Speed up the nightly build', '缩短每日构建时间'],
  },
  {
    dirs: ['docs', 'image'],
    flavor: ['Yunnan ham', '云腿'], title: ['Lunar Librarian', '月球图书管理员'],
    work: ['Walk through the first cache hit', '给快速入门补上第一次缓存命中的示例'],
  },
  {
    dirs: ['mooncake-conductor', 'mooncake-p2p-store', 'mooncake-reshard'],
    flavor: ['Snow skin', '冰皮'], title: ['Orbit Coordinator', '轨道调度师'],
    work: ['Retry a failed handoff between workers', '为工作节点间的交接增加失败重试'],
  },
  {
    dirs: ['mooncake-ep', 'mooncake-pg'],
    flavor: ['Coconut cream', '奶油椰蓉'], title: ['Signal Master', '星际通信师'],
    work: ['Overlap communication with computation', '让通信与计算并行执行'],
  },
  {
    dirs: ['mooncake-integration', 'mooncake-wheel', 'python'],
    flavor: ['Molten custard', '流心奶黄'], title: ['Galaxy Bridge Builder', '星际架桥师'],
    work: ['Simplify the Python setup', '简化 Python 环境配置'],
  },
  {
    dirs: ['mooncake-store-rs', 'mooncake-store'],
    flavor: ['Lotus & egg yolk', '莲蓉蛋黄'], title: ['Cache Architect', '缓存建筑师'],
    work: ['Keep hot KV blocks in memory', '在内存中保留高频访问的 KV 块'],
  },
  {
    dirs: ['mooncake-transfer-engine'],
    flavor: ['Rose & red bean', '玫瑰豆沙'], title: ['Photon Courier', '光速搬运工'],
    work: ['Retry stalled RDMA transfers', '为停滞的 RDMA 传输增加重试'],
  },
  other,
];
const byDirectory = new Map(recipes.flatMap(recipe => recipe.dirs.map(dir => [dir, recipe])));
const directories = [...byDirectory.keys()];

// One primary directory per distinct PR. Rank directories before looking up any flavors.
export function rankDirectories(primaryDirs) {
  const counts = new Map(directories.map(dir => [dir, 0]));
  for (const dir of primaryDirs) counts.set(dir, (counts.get(dir) ?? 0) + 1);
  return [...counts]
    .sort(([a, n], [b, m]) => m - n || a.localeCompare(b, 'en'))
    .map(([dir, count]) => ({ dir, count, flavor: (byDirectory.get(dir) ?? other).flavor }));
}

function samplePRs(login, total, community) {
  if (login === 'nova-io') return ['docs'];
  let dirs = ['mooncake-transfer-engine', 'mooncake-store', 'mooncake-integration', 'docs', 'python'];
  if (login === 'orbit-cat') dirs = ['mooncake-store', 'mooncake-transfer-engine', 'mooncake-store-rs', 'cmake', 'docs'];
  else if (!community && login !== 'luna-dev') {
    const offset = hashName(login) % directories.length;
    dirs = dirs.map((_, i) => directories[(offset + 7 * i) % directories.length]);
  }
  // Keep the sample's 42 / 27 / 18 / 9 / 4 percent distribution.
  const cutoffs = [.42, .69, .87, .96, 1];
  return Array.from({ length: total }, (_, i) => dirs[cutoffs.findIndex(end => i + .5 <= end * total)]);
}

function areaName(dir) {
  const names = { 'mooncake-store': 'Mooncake Store', 'mooncake-store-rs': 'Store (Rust)',
    'mooncake-p2p-store': 'P2P Store', 'mooncake-ep': 'EP', 'mooncake-pg': 'PG', 'mooncake-rl': 'RL',
    docs: 'Documentation', cmake: 'CMake', '.github': 'GitHub Actions' };
  return names[dir] ?? dir.replace(/^mooncake-/, '').replaceAll('-', ' ').replace(/\b\w/g, c => c.toUpperCase());
}

const crew = ['sora-7', 'amberbyte', 'kiko-lab', 'kai-zen', 'stella-p', 'comet-x'];

export function sample(login, community = false) {
  const seed = hashName(login);
  const profile = profiles.find(item => item.login === login);
  const reviewer = login === 'orbit-cat';
  const first = login === 'nova-io';
  const demo = login === 'luna-dev';
  let months = [0, 0, 3, 2, 5, 4, 0, 6, 5, 13, 7, 2];
  if (community) months = [93, 119, 138, 157, 140, 205, 194, 220, 198, 263, 294, 168];
  else if (reviewer) months = [7, 9, 13, 12, 8, 17, 5, 19, 14, 21, 12, 10];
  else if (first) months = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0];
  else if (!demo) months = months.map((value, i) => (value + (seed >>> (2 * i))) % 15);

  const total = months.reduce((sum, n) => sum + n, 0);
  const merged = reviewer ? 0 : total;
  let reviewed = demo ? 128 : 11 + seed % 105;
  if (community) reviewed = 3742;
  if (reviewer) reviewed = total;
  if (first) reviewed = 0;
  const active = months.filter(Boolean).length;
  const mentees = reviewer ? 27 : Math.floor(reviewed / 9);
  let partners = mentees + 9 + seed % 12;
  if (first) partners = 3;
  if (reviewer) partners = 41;
  const peers = community ? ['vLLM', 'SGLang', 'LMCache', 'RL', 'PyTorch', 'TensorRT'] :
    crew.filter(name => name !== login).slice(0, Math.min(6, partners));
  const peak = months.indexOf(Math.max(...months));
  const start = months.findIndex(Boolean);
  const releases = community ? 8 : first ? 1 : 2 + seed % 5;
  const ranking = rankDirectories(samplePRs(login, merged || reviewed, community));
  const top = ranking[0];
  const topic = { ...(byDirectory.get(top.dir) ?? other), name: areaName(top.dir) };
  const activeDirs = ranking.filter(row => row.count);
  const areas = activeDirs.map(row => areaName(row.dir));
  const counts = activeDirs.map(row => row.count);
  const titles = [];
  if (first) titles.push(['First Moonwalker', '首次登月']);
  if (merged >= 3) titles.push(topic.title);
  if (reviewed >= 50 && reviewed >= 2 * merged) titles.push(['Human CI', '人形 CI']);
  if (active === 12) titles.push(['Never Evicted', '永不淘汰']);
  if (mentees >= 10) titles.push(['First Landing Guide', '新人导师']);
  if (community) titles.splice(0, titles.length, ['One Mooncake', '共建一轮明月']);

  return {
    name: profile?.name ?? login.replaceAll('-', ' ').replace(/\b\w/g, c => c.toUpperCase()),
    avatar: profile?.avatar,
    login, seed, community, reviewer, first, topic, areas, months, peak, start, active,
    merged, reviewed, peers, partners, mentees, releases, titles: titles.slice(0, 3), counts,
    percentile: demo ? 5 : null,
    ranking, flavor: community || !top.count ? other.flavor : top.flavor,
    added: first ? 39 : demo ? 18492 : merged * (72 + seed % 352),
    removed: first ? 8 : demo ? 6721 : merged * (24 + seed % 140),
    issues: Math.round(reviewed * .28),
    buddyCount: first ? 1 : reviewer ? 18 : Math.ceil(merged * .38),
    pr: first ? 4107 : 1280 + seed % 1300,
    contributors: 486, newcomers: 214,
  };
}

// Make the artwork and copy follow the same set of milestones in both languages.
export function chapters(data, t) {
  const { login, topic, merged, reviewed, active, peak, months, first, reviewer, community } = data;
  const title = pair => t(...pair);
  const count = n => n.toLocaleString('en-US');
  const month = i => t(['January','February','March','April','May','June','July','August','September','October','November','December'][i], (i + 1) + ' 月');
  const result = [];
  function add(scene, label, headline, description, metrics = [], detail = '') {
    result.push({ scene, label, headline, description, metrics, detail });
  }

  if (community) {
    add('landing', t('Mooncake community','Mooncake 社区'), t('One shared *orbit.*','同一条*轨道*'),
      t('In this sample year, 486 contributors built Mooncake together. For 214 of them, it was their first landing.',
        '这一年，486 位贡献者一起建设了 Mooncake。其中 214 位是第一次登月。'),
      [[data.contributors,t('contributors','贡献者')],[data.newcomers,t('new arrivals','新伙伴')]]);
  } else {
    add('landing', t('First contact','第一次接触'), t('Hello, *@' + login + '.*','你好，*@' + login + '*'),
      reviewer
        ? t('Your year began with a review. You spotted a missing retry in a transfer test.', '你今年的第一次贡献是一次评审。你发现一个传输测试少了重试逻辑。')
        : t('Your first merge of 2026 landed on ' + month(data.start) + ' 14.', '你在 2026 年的第一条 PR 于 ' + month(data.start) + ' 14 日合入。'),
      [], 'PR #' + data.pr + '  ·  ' + (reviewer ? t('Test a stalled transfer','测试传输停滞的情况') : title(topic.work)));
  }
  if (merged) {
    add('blocks', t('The blocks you built','你构建的缓存世界'),
      first ? t('One *pull request.*','一次*合入*') : t(count(merged) + ' PRs *merged.*',count(merged) + ' 个 PR *已合入*'),
      first ? t('Your example helped new users check that their first KV block was cached.', '你补充的示例让新用户能确认第一块 KV Cache 是否已成功写入。')
        : t(community ? 'Each block carries a change from the community into Mooncake.' : 'You added new paths through the code and cleared out old ones.',
          community ? '这些发光的方块，带着大家的改动进入了 Mooncake。' : '你为代码开辟了新路径，也让一些旧代码光荣退休。'),
      [['+' + count(data.added), t('lines added','新增行数')],['−' + count(data.removed),t('lines removed','删减行数')]],
      data.percentile ? t('Top ' + data.percentile + '% by merged PRs', '按合入 PR 数量排名前 ' + data.percentile + '%') : '');
  }
  if (!first) {
    add('dna', t('Mooncake DNA','技术 DNA'), '*' + topic.name + '*',
      t(community ? 'This is where the most changes landed.' : reviewer ? 'This is where you reviewed the most pull requests.' : 'This is where you left your biggest mark.',
        community ? '这里汇聚了最多的改动。' : reviewer ? '你评审最多的 PR 来自这里。' : '这是你今年合入 PR 最多的模块。'),
      [], t('Each PR counts toward one top-level directory.', '每个 PR 只计入一个一级目录，扇区大小表示数量。'));
    add('orbit', t('A year in orbit','年度轨道'), t('*' + month(peak) + '* lit up.','*' + month(peak) + '*，最闪耀'),
      t('The busiest month brought ' + months[peak] + (reviewer ? ' reviews.' : ' merged PRs.'),
        '这个月' + (reviewer ? '，你评审了 ' : '，共合入 ') + months[peak] + ' 个 PR。'),
      [[active + '/12', t('active months','活跃月份')],[months[peak],t('monthly peak','单月峰值')]]);
  }
  add('network', t(community ? 'Across the ecosystem' : 'Zero-copy friendship', community ? '生态连接' : '零拷贝的友谊'),
    community ? t('Connected *worlds.*','相连的*星球*') : t('You and *@' + data.peers[0] + '*','你和 *@' + data.peers[0] + '*'),
    community ? t('Follow the connections between Mooncake and its neighbors in open source.', '沿着星图，看 Mooncake 和开源生态中的伙伴如何相连。')
      : reviewer ? t('You reviewed 18 of their PRs, more than anyone else’s.', '你为这位伙伴评审了 18 个 PR，是你帮助最多的人。')
      : first ? t('Three reviewers welcomed you. This was the first person to leave feedback.', '三位评审者欢迎你的到来。这位伙伴最先留下了反馈。')
      : t('Your closest reviewer read ' + data.buddyCount + ' of your pull requests.', '这位最常合作的伙伴评审了你的 ' + data.buddyCount + ' 个 PR。'),
    community ? [] : [[data.partners,t('collaborators','合作伙伴')],[data.buddyCount,t('PRs together','共同参与的 PR')]]);
  if (reviewed) {
    add('review', t('The review queue','代码评审'), t(count(reviewed) + ' PRs *reviewed.*','评审了 *' + count(reviewed) + '* 个 PR'),
      t(community ? 'From reproducing an issue to checking a fix, a second pair of eyes made the difference.'
        : 'You helped ' + data.mentees + ' newcomers through their first pull requests.',
        community ? '从复现问题到验证修复，每一次交叉检查都很重要。' : '你陪伴 ' + data.mentees + ' 位新贡献者走过了第一次 PR 评审。'),
      [[data.issues,t('issues discussed','参与讨论的 Issue')],[community ? data.newcomers : data.mentees,t('new contributors','新贡献者')]]);
  }
  if (merged) {
    add('journey',t('From idea to release','从想法到发布'),
      t(community ? 'Eight *launches.*' : 'Ready for *liftoff.*',community ? '八次*发射*' : '准备*升空*'),
      t(community ? 'Eight stable releases carried the community’s work into the world.' :
        'PR #' + data.pr + ' made it into v0.3.14. ' + (first ? 'Your very first change shipped.' : 'Your work shipped in ' + data.releases + ' releases this year.'),
        community ? '八个正式版本，把社区的成果送到了更多人手中。' :
        'PR #' + data.pr + ' 随 v0.3.14 发布。' + (first ? '你的第一份贡献，已经正式启航。' : '你的改动出现在今年的 ' + data.releases + ' 个正式版本里。')),
      [], community ? t('Featured journey · SSD prefetch','精选历程 · SSD 预取') : title(topic.work));
  }
  if (!community) {
    const reason = first ? t('Your first contribution landed in 2026.', '2026 年，你的第一条 PR 合入了主干。')
      : reviewer ? t('You reviewed ' + reviewed + ' PRs across all twelve months.', '十二个月里，每个月都能看见你的评审记录，全年共评审了 ' + reviewed + ' 个 PR。')
      : t(data.counts[0] + ' of your ' + merged + ' merges were in ' + topic.name + '.', '你的 ' + merged + ' 次合入中，有 ' + data.counts[0] + ' 次在 ' + topic.name + '。');
    add('identity',t('Your 2026 title','年度称号'), '*' + title(data.titles[0]) + '*',reason,[],data.titles.slice(1).map(title).join('   ✦   '));
  }
  add('cake',t('Fresh from the oven','新鲜出炉'), '*' + title(data.flavor) + '*',
    community
      ? t('This mooncake bears the seal of the Mooncake community.', '这枚月饼中央，刻着 Mooncake 社区的共同印记。')
      : t('Baked for @' + login + ', with your own seal at the center.', '这枚月饼中央，刻着 @' + login + ' 的专属印记。'),
    [], community ? t('Everyone brought something to the mix.', '这份馅料，来自大家的共同贡献。')
      : data.ranking[0].dir + '  ·  ' + (reviewer
        ? t(data.counts[0] + ' PRs reviewed', '评审了 ' + data.counts[0] + ' 个 PR')
        : t(data.counts[0] + (data.counts[0] === 1 ? ' PR merged' : ' PRs merged'), '合入了 ' + data.counts[0] + ' 个 PR')));
  add('poster',t('Mooncake Wrapped 2026','Mooncake Wrapped 2026'),t('Take it *home.*','收下这枚*月饼*'),
    t('Choose a shape and save your keepsake.', '选择海报尺寸，保存这份年度纪念。'));
  return result;
}
