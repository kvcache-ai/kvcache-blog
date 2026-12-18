// Fictional fixtures for this preview. No GitHub profile or activity is fetched.
const monthlyPattern = [0, 0, 3, 2, 5, 4, 0, 6, 5, 13, 7, 2];
export const profiles = [
  {
    login: 'luna-dev', name: 'Luna Chen', avatar: 'luna.svg',
    months: monthlyPattern, reviewed: 128,
    added: 18492, removed: 6721, percentile: 5,
    firstPR: { number: 2300, title: 'Retry stalled RDMA transfers', mergedOn: '2026-03-14' },
  },
  {
    login: 'nova-io', name: 'Nova Ray', avatar: 'nova.svg',
    months: [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0], reviewed: 0,
    partners: 3, added: 39, removed: 8,
    firstPR: { number: 4107, title: '给快速入门补上第一次缓存命中的示例', mergedOn: '2026-10-14' },
  },
];

export function hashName(name) {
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
const directories = [...byDirectory.keys()];

// One primary directory per distinct PR. Rank directories before looking up any flavors.
export function rankDirectories(primaryDirs) {
  const counts = new Map();
  for (const dir of primaryDirs ?? []) {
    if (typeof dir === 'string' && dir) counts.set(dir, (counts.get(dir) ?? 0) + 1);
  }
  const ranking = [...counts].sort(([a, n], [b, m]) => m - n || a.localeCompare(b, 'en'));
  const [topDirectory] = ranking[0] ?? [];
  const recipe = byDirectory.get(topDirectory) ?? pineapple;
  return { ranking, recipe };
}

function samplePRs(login, total, community) {
  if (login === 'nova-io') return ['docs'];
  if (login === 'root-only') return []; // Changes to files at the repository root.
  let dirs = ['mooncake-transfer-engine', 'mooncake-store', 'mooncake-integration', 'docs', 'python'];
  if (!community && login !== 'luna-dev') {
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
const sampleTitles = [
  'Update the example configuration',
  'Speed up the nightly build',
  'Retry a failed handoff between workers',
  'Overlap communication with computation',
  'Simplify the Python setup',
  'Keep hot KV blocks in memory',
];

export function sample(login, community = false) {
  if (community) login = 'mooncake';
  const seed = hashName(login);
  const profile = profiles.find(item => item.login === login);
  let months = profile?.months;
  if (community) months = [93, 119, 138, 157, 140, 205, 194, 220, 198, 263, 294, 168];
  else if (login === 'orbit-cat') months = Array(12).fill(0); // No merges, even with reviews.
  else if (!months) months = monthlyPattern.map((n, i) => (n + (seed >>> (2 * i))) % 15);

  const merged = months.reduce((sum, n) => sum + n, 0);
  if (!community && merged < 1) return { ...sample('mooncake', true), noMerges: true };

  const reviewed = community ? 3742 : profile?.reviewed ?? 11 + seed % 105;
  const active = months.filter(Boolean).length;
  const mentees = Math.floor(reviewed / 9);
  const partners = profile?.partners ?? mentees + 9 + seed % 12;
  const peers = community ? ['vLLM', 'SGLang', 'LMCache', 'RL', 'PyTorch', 'TensorRT'] :
    crew.filter(name => name !== login).slice(0, Math.min(6, partners));
  const peak = months.indexOf(Math.max(...months));
  const firstPR = community ? null : profile?.firstPR ?? {
    number: 1280 + seed % 1300,
    title: login === 'root-only' ? 'Clarify the project README' : sampleTitles[seed % sampleTitles.length],
    mergedOn: '2026-' + String(months.findIndex(Boolean) + 1).padStart(2, '0') + '-14',
  };
  const releases = community ? 8 : Math.min(merged, 2 + seed % 5);
  const { ranking, recipe } = rankDirectories(samplePRs(login, merged, community));
  const areas = ranking.map(([dir]) => areaName(dir));
  const counts = ranking.map(([, count]) => count);
  const topic = { ...recipe, name: areas[0] };
  const titles = [topic.title];
  if (reviewed >= 50 && reviewed >= 2 * merged) titles.push(['Human CI', '人形 CI']);
  if (active === 12) titles.push(['Never Evicted', '永不淘汰']);
  if (mentees >= 10) titles.push(['First Landing Guide', '新人导师']);
  if (community) titles.splice(0, titles.length, ['One Mooncake', '共建一轮明月']);

  return {
    name: profile?.name ?? login.replaceAll('-', ' ').replace(/\b\w/g, c => c.toUpperCase()),
    avatar: profile?.avatar,
    login, seed, community, firstPR, topic, areas, months, peak, active,
    merged, reviewed, peers, partners, mentees, releases, titles: titles.slice(0, 3), counts,
    percentile: profile?.percentile,
    flavor: community ? mixedNuts.flavor : recipe.flavor,
    added: profile?.added ?? merged * (72 + seed % 352),
    removed: profile?.removed ?? merged * (24 + seed % 140),
    issues: Math.round(reviewed * .28),
    buddyCount: Math.ceil(merged * .38),
    contributors: 486, newcomers: 214,
  };
}

// Make the artwork and copy follow the same set of milestones in both languages.
export function chapters(data, t) {
  const { login, topic, merged, reviewed, active, peak, months, firstPR, community } = data;
  const title = pair => t(...pair);
  const count = n => n.toLocaleString('en-US');
  const month = i => t(['January','February','March','April','May','June','July','August','September','October','November','December'][i], (i + 1) + ' 月');
  const result = [];
  function add(scene, label, headline, description, metrics = [], detail = '') {
    result.push({ scene, label, headline, description, metrics, detail });
  }

  if (community) {
    add('landing', t('Mooncake community','Mooncake 社区'), t('One shared *orbit.*','同一条*轨道*'),
      data.noMerges
        ? t('No merged PRs for you in this sample year. Here’s the community recap.', '示例数据中没有你的合入记录，一起看看社区的年度回顾吧。')
        : t('In this sample year, 486 contributors built Mooncake together. For 214 of them, it was their first landing.',
          '这一年，486 位贡献者一起建设了 Mooncake。其中 214 位是第一次登月。'),
      [[data.contributors,t('contributors','贡献者')],[data.newcomers,t('new arrivals','新伙伴')]]);
  } else {
    add('landing', t('Your year in Mooncake','你与 Mooncake 的这一年'), t('Hello, *@' + login + '.*','你好，*@' + login + '*'),
      t('Let’s go back to where your 2026 story began.', '让我们回到 2026 年故事开始的地方。'));
    const date = new Date(firstPR.mergedOn).toLocaleDateString(t('en-US','zh-CN'), { dateStyle: 'long', timeZone: 'UTC' });
    add('firstPR', t('Your first merged PR','你合入的第一个 PR'), firstPR.title,
      t('Merged on ' + date, date + ' 合入') + '  ·  PR #' + firstPR.number);
  }
  const prCount = n => count(n) + (n === 1 ? ' PR' : ' PRs');
  add('blocks', t('The blocks you built','你构建的缓存世界'),
    t(prCount(merged) + ' *merged.*',count(merged) + ' 个 PR *已合入*'),
    t(community ? 'Each block carries a change from the community into Mooncake.' : 'You added new paths through the code and cleared out old ones.',
      community ? '这些发光的方块，带着大家的改动进入了 Mooncake。' : '你为代码开辟了新路径，也让一些旧代码光荣退休。'),
    [['+' + count(data.added), t('lines added','新增行数')],['−' + count(data.removed),t('lines removed','删减行数')]],
    data.percentile ? t('Top ' + data.percentile + '% by merged PRs', '按合入 PR 数量排名前 ' + data.percentile + '%') : '');
  if (data.counts.length) {
    add('dna', t('Mooncake DNA','技术 DNA'), '*' + topic.name + '*',
      t(community ? 'This is where the most changes landed.' : 'This is where you left your biggest mark.',
        community ? '这里汇聚了最多的改动。' : '这是你今年合入 PR 最多的模块。'),
      [], t('Each PR counts toward one top-level directory.', '每个 PR 只计入一个一级目录，扇区大小表示数量。'));
  }
  add('orbit', t('A year in orbit','年度轨道'), t('*' + month(peak) + '* lit up.','*' + month(peak) + '*，最闪耀'),
    t('The busiest month saw ' + prCount(months[peak]) + ' merged.', '这个月，共合入 ' + months[peak] + ' 个 PR。'),
    [[active + '/12', t('active months','活跃月份')],[months[peak],t('monthly peak','单月峰值')]]);
  add('network', t(community ? 'Across the ecosystem' : 'Zero-copy friendship', community ? '生态连接' : '零拷贝的友谊'),
    community ? t('Connected *worlds.*','相连的*星球*') : t('You and *@' + data.peers[0] + '*','你和 *@' + data.peers[0] + '*'),
    community ? t('Follow the connections between Mooncake and its neighbors in open source.', '沿着星图，看 Mooncake 和开源生态中的伙伴如何相连。')
      : t('Your closest collaborator reviewed ' + data.buddyCount + ' of your pull requests.', '这位最常合作的伙伴评审了你的 ' + data.buddyCount + ' 个 PR。'),
    community ? [] : [[data.partners,t('collaborators','合作伙伴')],[data.buddyCount,t('PRs together','共同参与的 PR')]]);
  if (reviewed) {
    add('review', t('The review queue','代码评审'), t(count(reviewed) + ' PRs *reviewed.*','评审了 *' + count(reviewed) + '* 个 PR'),
      t(community ? 'From reproducing an issue to checking a fix, a second pair of eyes made the difference.'
        : 'You helped ' + data.mentees + ' newcomers through their first pull requests.',
        community ? '从复现问题到验证修复，每一次交叉检查都很重要。' : '你陪伴 ' + data.mentees + ' 位新贡献者走过了第一次 PR 评审。'),
      [[data.issues,t('issues discussed','参与讨论的 Issue')],[community ? data.newcomers : data.mentees,t('new contributors','新贡献者')]]);
  }
  add('journey',t('From idea to release','从想法到发布'),
    t(community ? 'Eight *launches.*' : 'Ready for *liftoff.*',community ? '八次*发射*' : '准备*升空*'),
    t(community ? 'Eight stable releases carried the community’s work into the world.' :
      'PR #' + firstPR.number + ' made it into v0.3.14. Your work shipped in ' + data.releases + (data.releases === 1 ? ' release' : ' releases') + ' this year.',
      community ? '八个正式版本，把社区的成果送到了更多人手中。' :
      'PR #' + firstPR.number + ' 随 v0.3.14 发布。你的改动出现在今年的 ' + data.releases + ' 个正式版本里。'),
    [], community ? t('Featured journey · SSD prefetch','精选历程 · SSD 预取') : firstPR.title);
  if (!community) {
    const reason = !data.counts.length ? t('Your changes landed at the root of the project.', '你的改动落在了项目根目录。')
      : t('You merged ' + prCount(data.counts[0]) + ' in ' + topic.name + '.', '你的 ' + merged + ' 次合入中，有 ' + data.counts[0] + ' 次在 ' + topic.name + '。');
    add('identity',t('Your 2026 title','年度称号'), '*' + title(data.titles[0]) + '*',reason,[],data.titles.slice(1).map(title).join('   ✦   '));
  }
  add('cake',t('Fresh from the oven','新鲜出炉'), '*' + title(data.flavor) + '*',
    community
      ? t('This mooncake bears the seal of the Mooncake community.', '这枚月饼中央，刻着 Mooncake 社区的共同印记。')
      : t('Baked for @' + login + ', with your own seal at the center.', '这枚月饼中央，刻着 @' + login + ' 的专属印记。'));
  add('poster',t('Mooncake Wrapped 2026','2026 · Mooncake 年度回顾'),t('Take it *home.*','收下这枚*月饼*'),
    t('Choose a shape and save your keepsake.', '选择海报尺寸，保存这份年度纪念。'));
  return result;
}
