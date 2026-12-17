// Fictional fixtures for this preview. No GitHub profile or activity is fetched.
export const profiles = [
  { login: 'luna-dev', name: 'Luna Chen', role: 'Developer', avatar: 'luna.svg' },
  { login: 'orbit-cat', name: 'Orbit Cat', role: 'Reviewer', avatar: 'orbit.svg' },
  { login: 'nova-io', name: 'Nova Ray', role: 'First contribution', avatar: 'nova.svg' },
];

export function hashName(name) {
  let hash = 0;
  for (const letter of name.toLowerCase()) hash = (31 * hash + letter.charCodeAt(0)) >>> 0;
  return hash;
}

const topics = [
  {
    name: 'Transfer Engine', title: 'Photon Courier',
    flavor: 'Molten custard', work: 'Retry stalled RDMA transfers',
  },
  {
    name: 'Mooncake Store', title: 'Cache Architect',
    flavor: 'Lotus seed', work: 'Keep hot KV blocks in memory',
  },
  {
    name: 'SSD Offloading', title: 'Keeper of Cold Data',
    flavor: 'Black sesame', work: 'Prefetch KV blocks from SSD',
  },
  {
    name: 'Integration', title: 'Galaxy Bridge Builder',
    flavor: 'Mixed nut', work: 'Share a prefix across workers',
  },
  {
    name: 'Documentation', title: 'Lunar Librarian',
    flavor: 'Matcha', work: 'Walk through the first cache hit',
  },
];

const crew = ['sora-7', 'amberbyte', 'kiko-lab', 'kai-zen', 'stella-p', 'comet-x'];

export function sample(login, community = false) {
  const seed = hashName(login);
  const profile = profiles.find(item => item.login === login);
  const reviewer = login === 'orbit-cat';
  const first = login === 'nova-io';
  const demo = login === 'luna-dev';
  let offset = seed % topics.length;
  if (first) offset = 4;
  if (demo || community || reviewer) offset = 0;
  const topic = topics[offset];
  const areas = topics.slice(offset).concat(topics.slice(0, offset)).map(item => item.name);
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
  const distribution = first ? [1] : [0.42, 0.27, 0.18, 0.09, 0.04];
  const counts = distribution.map(fraction => Math.round(fraction * total));
  counts[0] += total - counts.reduce((sum, n) => sum + n, 0);
  const titles = [];
  if (first) titles.push('First Moonwalker');
  if (merged >= 3) titles.push(topic.title);
  if (reviewed >= 50 && reviewed >= 2 * merged) titles.push('Human CI');
  if (active === 12) titles.push('Never Evicted');
  if (mentees >= 10) titles.push('First Landing Guide');
  if (community) titles.splice(0, titles.length, 'One Mooncake');

  return {
    name: profile?.name ?? login.replaceAll('-', ' ').replace(/\b\w/g, c => c.toUpperCase()),
    avatar: profile?.avatar,
    login, seed, community, reviewer, first, topic, areas, months, peak, start, active,
    merged, reviewed, peers, partners, mentees, releases, titles: titles.slice(0, 3), counts,
    percentile: demo ? 5 : null,
    flavor: community ? 'Mixed nut' : reviewer ? 'Double yolk' : topic.flavor,
    added: first ? 39 : demo ? 18492 : merged * (72 + seed % 352),
    removed: first ? 8 : demo ? 6721 : merged * (24 + seed % 140),
    issues: Math.round(reviewed * .28),
    buddyCount: first ? 1 : reviewer ? 18 : Math.ceil(merged * .38),
    pr: first ? 4107 : 1280 + seed % 1300,
    contributors: 486, newcomers: 214,
  };
}

export function chapters(data) {
  const { login, topic, merged, reviewed, active, peak, months, first, reviewer, community } = data;
  const count = n => n.toLocaleString('en-US');
  const month = i => ['January','February','March','April','May','June','July','August','September','October','November','December'][i];
  const result = [];
  function add(scene, label, headline, description, metrics = [], detail = '') {
    result.push({ scene, label, headline, description, metrics, detail });
  }

  if (community) {
    add('landing', 'Mooncake community', 'One shared *orbit.*',
      'In this sample year, 486 contributors built Mooncake together. For 214 of them, it was their first landing.',
      [[data.contributors,'contributors'],[data.newcomers,'new arrivals']]);
  } else {
    add('landing', 'First contact', 'Hello, *@' + login + '.*',
      reviewer
        ? 'Your year began with a review. You spotted a missing retry in a transfer test.'
        : 'Your first merge of 2026 landed on ' + month(data.start) + ' 14.',
      [], 'PR #' + data.pr + '  ·  ' + (reviewer ? 'Test a stalled transfer' : topic.work));
  }
  if (merged) {
    add('blocks', 'The blocks you built',
      first ? 'One *pull request.*' : count(merged) + ' PRs *merged.*',
      first ? 'Your example helped new users check that their first KV block was cached.'
        : community ? 'Each block carries a change from the community into Mooncake.' : 'You added new paths through the code and cleared out old ones.',
      [['+' + count(data.added), 'lines added'],['−' + count(data.removed),'lines removed']],
      data.percentile ? 'Top ' + data.percentile + '% by merged PRs' : '');
  }
  if (!first) {
    add('dna', 'Mooncake DNA', '*' + topic.name + '*',
      community ? 'This is where the most changes landed.' : reviewer ? 'This is where you reviewed the most pull requests.' : 'This is where you left your biggest mark.',
      [], 'Each segment shows one primary area per PR.');
    add('orbit', 'A year in orbit', '*' + month(peak) + '* lit up.',
      'The busiest month brought ' + months[peak] + (reviewer ? ' reviews.' : ' merged PRs.'),
      [[active + '/12', 'active months'],[months[peak],'monthly peak']]);
  }
  add('network', community ? 'Across the ecosystem' : 'Zero-copy friendship',
    community ? 'Connected *worlds.*' : 'You and *@' + data.peers[0] + '*',
    community ? 'Follow the connections between Mooncake and its neighbors in open source.'
      : reviewer ? 'You reviewed 18 of their PRs, more than anyone else’s.'
      : first ? 'Three reviewers welcomed you. This was the first person to leave feedback.'
      : 'Your closest reviewer read ' + data.buddyCount + ' of your pull requests.',
    community ? [] : [[data.partners,'collaborators'],[data.buddyCount,'PRs together']]);
  if (reviewed) {
    add('review', 'The review queue', count(reviewed) + ' PRs *reviewed.*',
      community ? 'From reproducing an issue to checking a fix, a second pair of eyes made the difference.'
        : 'You helped ' + data.mentees + ' newcomers through their first pull requests.',
      [[data.issues,'issues discussed'],[community ? data.newcomers : data.mentees,'new contributors']]);
  }
  if (merged) {
    add('journey','From idea to release',
      community ? 'Eight *launches.*' : 'Ready for *liftoff.*',
      community ? 'Eight stable releases carried the community’s work into the world.' :
        'PR #' + data.pr + ' made it into v0.3.14. ' + (first ? 'Your very first change shipped.' : 'Your work shipped in ' + data.releases + ' releases this year.'),
      [], community ? 'Featured journey · SSD prefetch' : topic.work);
  }
  if (!community) {
    const reason = first ? 'Your first contribution landed in 2026.'
      : reviewer ? 'You reviewed ' + reviewed + ' PRs across all twelve months.'
      : data.counts[0] + ' of your ' + merged + ' merges were in ' + topic.name + '.';
    add('identity','Your 2026 title', '*' + data.titles[0] + '*',reason,[],data.titles.slice(1).join('   ✦   '));
  }
  add('cake','Fresh from the oven', '*' + data.flavor + '*',
    'Twelve petals mark the months. The busiest ones grew the longest, around a seal made just for ' + (community ? 'the community.' : '@' + login + '.'),
    [], 'The filling comes from ' + (community ? 'everyone’s work.' : reviewer ? 'your reviews.' : topic.name + '.'));
  add('poster','Mooncake Wrapped 2026','Take it *home.*',
    'Choose a shape and save your keepsake.');
  return result;
}
