import { cutoff, formatDate, getRecap, chapters, profiles } from './recap.js';
import { ready, sky, animate, bake, loadAvatar, drawPoster, placePlanet } from './art.js';

const byId = id => document.getElementById(id);
const handle = byId('handle');
const choices = byId('choices');
const sound = byId('sound');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const url = new URL(location.href);
let language = url.searchParams.get('lang') === 'zh' ? 'zh' : 'en';
const t = (en, zh) => language === 'zh' ? zh : en;
const posterFormats = ['16:9', '9:16'];

let data;
let cake;
let avatarReady;
let slides = [];
let index = 0;
let format;
let auto = false;
let timer;
let stopAnimation;
let audio;
let soundEnabled = true;
let loading = false;
let selected = -1;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function button(label, action, style = 'chip') {
  const node = element('button', label, style);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}

function translate() {
  document.documentElement.lang = language;
  for (const node of document.querySelectorAll('[data-zh]')) {
    node.dataset.en ??= node.textContent;
    node.textContent = t(node.dataset.en, node.dataset.zh);
  }
  byId('language').ariaLabel = t('切换到中文', 'Switch to English');
  byId('home').ariaLabel = t('Start over', '返回首页');
  byId('progress').ariaLabel = t('Chapters', '章节');
  byId('notes').querySelector('button').ariaLabel = t('Close', '关闭');
  handle.placeholder = handle.ariaLabel = t('GitHub username', 'GitHub 用户名');
  const cutoffDate = formatDate(cutoff, t('en-US', 'zh-CN'), 'medium');
  const snapshot = byId('snapshot-note');
  snapshot.dateTime = cutoff;
  snapshot.textContent = t('Through ' + cutoffDate, '截至 ' + cutoffDate);
  const snapshotCutoff = byId('snapshot-cutoff');
  snapshotCutoff.dateTime = cutoff;
  snapshotCutoff.textContent = t('Jan 1–' + cutoffDate, '1 月 1 日至 ' + cutoffDate) +
    ' · ' + cutoff.slice(11, 19) + ' UTC';
  setSound(soundEnabled);
  if (data) {
    slides = chapters(data, t);
    renderSlide();
  }
}

function updateUrl() {
  url.searchParams.delete('u');
  url.searchParams.delete('community');
  if (data?.community) url.searchParams.set('community', '1');
  else if (data) url.searchParams.set('u', data.login);
  if (language === 'zh') url.searchParams.set('lang', 'zh');
  else url.searchParams.delete('lang');
  history.replaceState(null, '', url);
}

function setSound(enabled) {
  soundEnabled = enabled;
  const label = enabled ? t('Sound on','声音已开') : t('Sound off','声音已关');
  sound.setAttribute('aria-pressed', String(enabled));
  sound.ariaLabel = label;
  byId('sound-text').textContent = label;
  if (!enabled) {
    audio?.close();
    audio = null;
  }
}

function chime() {
  if (!soundEnabled || audio?.state !== 'running') return;
  const pitch = [220, 247, 293.66, 329.63, 392][index % 5];
  [1, 1.5, 2].forEach((ratio, i) => {
    const note = audio.createOscillator();
    const volume = audio.createGain();
    const at = audio.currentTime + i * .19;
    note.frequency.value = pitch * ratio;
    volume.gain.setValueAtTime(0, at);
    volume.gain.linearRampToValueAtTime(.048, at + .06);
    volume.gain.exponentialRampToValueAtTime(.0001, at + 2.4);
    note.connect(volume).connect(audio.destination);
    note.start(at);
    note.stop(at + 2.5);
  });
}

// The preference starts on, but browsers may require a gesture before Web Audio can play.
async function unlockSound(event) {
  if (!soundEnabled || audio?.state === 'running' || (event && sound.contains(event.target))) return;
  // Keyboard activation of a button also produces a click.
  if (event?.type === 'keydown' && ['Enter', ' '].includes(event.key) && event.target.closest('button')) return;
  try {
    audio ??= new AudioContext();
    const context = audio;
    await context.resume();
    if (context === audio && !loading && (!event || data)) chime();
  } catch {
    setSound(false);
  }
}

sound.addEventListener('click', () => {
  setSound(!soundEnabled);
  if (soundEnabled) unlockSound();
});

function profileButton({ login, name }) {
  const node = button('@' + login, () => start(login));
  if (name !== login) node.append(element('small', name));
  return node;
}

function hideChoices() {
  choices.hidden = true;
  handle.setAttribute('aria-expanded','false');
  handle.removeAttribute('aria-activedescendant');
  selected = -1;
}

function suggest() {
  hideChoices();
  byId('error').replaceChildren();
  const query = handle.value.trim().replace(/^@/,'').toLowerCase();
  if (!query) return;
  const matches = profiles.filter(({ login }) => login.toLowerCase().includes(query)).slice(0, 5);
  if (!matches.length) return;
  choices.replaceChildren(...matches.map((profile,i) => {
    const node = profileButton(profile);
    node.setAttribute('role','option');
    node.id = 'option-' + i;
    node.tabIndex = -1;
    return node;
  }));
  choices.classList.toggle('above', innerHeight - handle.getBoundingClientRect().bottom < 190);
  choices.hidden = false;
  handle.setAttribute('aria-expanded','true');
}

handle.addEventListener('focus', suggest);
handle.addEventListener('input', suggest);
handle.addEventListener('blur', hideChoices);
choices.addEventListener('mousedown', event => event.preventDefault());
handle.addEventListener('keydown', event => {
  if (event.key === 'Escape') hideChoices();
  if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
    event.preventDefault();
    if (choices.hidden) suggest();
    if (choices.hidden) return;
    const options = [...choices.children];
    const next = event.key === 'ArrowDown' ? selected + 1 : selected < 0 ? -1 : selected - 1;
    selected = (next + options.length) % options.length;
    options.forEach((node,i) => node.setAttribute('aria-selected', String(i === selected)));
    handle.setAttribute('aria-activedescendant', options[selected].id);
  }
  if (event.key === 'Enter' && selected >= 0) {
    event.preventDefault();
    choices.children[selected].click();
  }
});

function showError(en, zh) {
  const message = element('span', t(en, zh));
  message.dataset.en = en;
  message.dataset.zh = zh;
  byId('error').replaceChildren(message);
}

function validName(value) {
  return /^[a-z0-9](?:[a-z0-9]|-(?=[a-z0-9])){0,38}$/i.test(value);
}

byId('lookup').addEventListener('submit', event => {
  event.preventDefault();
  const login = handle.value.trim().replace(/^@/, '');
  hideChoices();
  if (!validName(login)) {
    showError('Enter a valid GitHub username.', '请输入有效的 GitHub 用户名。');
    return;
  }
  start(login);
});

async function start(login) {
  if (loading) return;
  loading = true;
  hideChoices();
  const arrival = byId('arrival');
  arrival.hidden = false;
  byId('landing').inert = true;
  arrival.lastElementChild.textContent = t('Loading your recap…','正在加载年度回顾…');
  const step = () => new Promise(resolve => setTimeout(resolve, motion.matches ? 0 : 580));
  try {
    await Promise.all([ready, step(), document.fonts.load('100px Instrument'), document.fonts.load('16px "DM Sans"')]);
    const recap = getRecap(login);
    avatarReady = recap.community ? null : loadAvatar(recap);
    data = recap;
    format = posterFormats[0];
    cake = bake(data);
    slides = chapters(data, t);
    auto = false;
    byId('landing').hidden = true;
    document.querySelector('footer').hidden = true;
    byId('recap').hidden = false;
    byId('home').hidden = false;
    document.body.classList.add('playing');
    updateUrl();
    show(0);
    byId('next').focus({preventScroll:true});
  } catch (error) {
    console.error(error);
    home();
    showError('Could not load the recap. Refresh to try again.', '年度回顾加载失败，请刷新后重试。');
  } finally {
    loading = false;
    byId('landing').inert = false;
    arrival.hidden = true;
  }
}

function home() {
  clearTimeout(timer);
  stopAnimation?.();
  data = null;
  cake = null;
  avatarReady = null;
  slides = [];
  index = 0;
  byId('recap').hidden = true;
  byId('home').hidden = true;
  byId('landing').hidden = false;
  document.querySelector('footer').hidden = false;
  document.body.classList.remove('playing');
  updateUrl();
  window.scrollTo(0,0);
}

function save(canvas, name, trigger) {
  const downloadName = 'mooncake-2026-' + data.login + '-' + name + '.png';
  canvas.toBlob(blob => {
    if (!blob) {
      trigger.textContent = t('Try again', '重试');
      return;
    }
    const link = element('a');
    link.download = downloadName;
    link.href = URL.createObjectURL(blob);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }, 'image/png');
}

function posterControls(copy) {
  const formats = element('div', undefined, 'actions');
  const poster = byId('poster');
  let avatar;
  const owner = data.community ? t('the Mooncake community', 'Mooncake 社区') : data.name + ' (@' + data.login + ')';
  poster.ariaLabel = t('Mooncake Wrapped 2026 poster for ' + owner, owner + ' 的 Mooncake 2026 年度海报') + ' · ' + t(...data.posterFlavor).join(' ');
  function choose(shape) {
    format = shape;
    for (const node of formats.children) node.setAttribute('aria-pressed',String(node.textContent === shape));
    drawPoster(poster, data, cake, format, avatar, t);
  }
  for (const shape of posterFormats) formats.append(button(shape, () => choose(shape)));
  choose(format);
  const actions = element('div', undefined, 'actions');
  const saveLabel = t('Save poster ↓','下载海报 ↓');
  const download = button(saveLabel, event => save(poster,format.replace(':','x'),event.currentTarget), 'primary');
  if (avatarReady) {
    const request = avatarReady;
    download.disabled = true;
    download.textContent = t('Loading avatar…', '加载头像中…');
    function allowWithoutAvatar() {
      download.disabled = false;
      download.textContent = t('Save without avatar ↓', '下载无头像海报 ↓');
    }
    // A slow request can still update the poster after download becomes available.
    const timer = setTimeout(allowWithoutAvatar, 5000);
    request.then(image => {
      clearTimeout(timer);
      if (request !== avatarReady || !download.isConnected) return;
      if (!image) return allowWithoutAvatar();
      avatar = image;
      choose(format);
      download.disabled = false;
      download.textContent = saveLabel;
    });
  }
  actions.append(
    download,
    button(t('Mooncake PNG ↓','透明月饼 ↓'), event => save(cake,'cake',event.currentTarget)),
    button(t('Copy link','复制链接'), async event => {
      const trigger = event.currentTarget;
      try {
        await navigator.clipboard.writeText(location.href);
        trigger.textContent = t('Copied!','已复制');
      } catch {
        window.prompt(t('Copy this recap link', '复制此回顾链接'), location.href);
      }
    })
  );
  copy.append(formats, actions);
}

function externalLink(label, url, className) {
  const link = element('a', label, className);
  link.href = url;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}

function awardPanel(awards) {
  const panel = element('section', undefined, 'awards');
  const count = awards.length;
  const label = t(count + (count === 1 ? ' extra title' : ' extra titles'), '已解锁 ' + count + ' 个额外称号');
  const list = element('div', undefined, 'award-list');
  const detail = element('div', undefined, 'award-detail');
  detail.setAttribute('aria-live', 'polite');
  panel.append(element('div', label, 'award-count'), list, detail);
  let current;
  for (const award of awards) {
    const name = t(...award.name);
    const rarity = t(...award.rarity.name);
    const description = t(...award.detail);
    const badge = button(name, select, 'award');
    badge.dataset.tier = award.tier;
    badge.style.setProperty('--tint', award.rarity.color);
    badge.ariaLabel = name + ' · ' + rarity;
    badge.setAttribute('aria-description', description);
    badge.setAttribute('aria-pressed', 'false');
    function select() {
      if (current === badge) return;
      current?.setAttribute('aria-pressed', 'false');
      current = badge;
      badge.setAttribute('aria-pressed', 'true');
      detail.style.setProperty('--tint', award.rarity.color);
      detail.replaceChildren(element('b', rarity), description);
    }
    badge.addEventListener('mouseenter', select);
    badge.addEventListener('focus', select);
    list.append(badge);
    if (!current) select();
  }
  return panel;
}

function writeSlide(slide) {
  const copy = byId('copy');
  const heading = element('h2');
  if (slide.scene === 'firstPR') {
    // PR titles can contain literal asterisks, markup and any language.
    heading.textContent = slide.headline;
    heading.translate = false;
    heading.className = 'pr-title';
  } else {
    const [before, highlight, after] = slide.headline.split('*');
    heading.append(before, element('em',highlight), after || '');
  }
  copy.replaceChildren(
    element('div',slide.label,'eyebrow'),
    heading,
    element('p',slide.description)
  );
  if (slide.metrics.length) {
    const stats = element('div',undefined,'metrics');
    for (const [number, label] of slide.metrics) {
      const item = element('span');
      item.append(element('b',number), label);
      stats.append(item);
    }
    copy.append(stats);
  }
  if (slide.detail) copy.append(element('p',slide.detail,'detail'));
  if (slide.scene === 'identity' && data.awards.length) copy.append(awardPanel(data.awards));
  byId('art').querySelector('.scene-links')?.remove();
  if (slide.scene === 'journey') {
    const track = element('div', undefined, 'scene-links release-track');
    for (const { tag, url, publishedAt } of data.releaseTimeline) {
      const link = externalLink(tag, url, 'release');
      const stamp = element('time', publishedAt.slice(0, 16).replace('T', ' '));
      stamp.dateTime = publishedAt;
      link.title = tag + ' · ' + publishedAt.slice(0, 19).replace('T', ' ') + ' UTC';
      link.append(stamp);
      track.append(link);
    }
    byId('art').append(track);
  }
  if (slide.links.length) {
    const planets = slide.scene === 'ecosystem';
    const links = element('div', undefined, planets ? 'scene-links planet-map' : 'recap-links');
    for (const [i, { url, label, description }] of slide.links.entries()) {
      const link = externalLink(label, url, planets ? 'planet' : 'chip');
      if (planets) placePlanet(link, i, slide.links.length);
      if (description) {
        link.title = description;
        link.ariaLabel = label + ' · ' + description;
      }
      links.append(link);
    }
    (planets ? byId('art') : copy).append(links);
  }
  if (slide.scene === 'poster') posterControls(copy);
}

function schedule() {
  clearTimeout(timer);
  const toggle = byId('toggle');
  const label = auto ? t('Pause', '暂停播放') : t('Autoplay', '自动播放');
  toggle.replaceChildren(element('span', undefined, auto ? 'pause' : 'play-icon'), label);
  if (auto && !document.hidden) timer = setTimeout(() => show(index + 1), 8000);
}

function show(target) {
  if (!slides[target]) return;
  index = target;
  renderSlide();
  chime();
  window.scrollTo(0,0);
}

function renderSlide() {
  stopAnimation?.();
  const slide = slides[index];
  const final = slide.scene === 'poster';
  if (final) auto = false;
  byId('toggle').hidden = final;
  byId('prev').disabled = !index;
  byId('position').textContent = (index+1) + ' / ' + slides.length;
  const next = final ? t('Replay','重新播放') : slide.scene === 'cake' ? t('My poster','生成海报') :
    slides[index+1].scene === 'cake' ? t('Bake mooncake','烘焙月饼') : t('Next','下一页');
  byId('next').replaceChildren(next, element('span', final ? '↻' : '→','arrow'));
  byId('progress').replaceChildren(...slides.map(({label},i) => {
    const step = button('', () => show(i), i < index ? 'past' : '');
    step.ariaLabel = step.title = label;
    if (i === index) step.setAttribute('aria-current','step');
    return step;
  }));
  byId('scene').hidden = final;
  byId('poster').hidden = !final;
  writeSlide(slide);
  if (!final) stopAnimation = animate(byId('scene'), slide.scene, data, cake, t);
  schedule();
}

byId('community').onclick = () => start();
byId('about').onclick = () => byId('notes').showModal();
byId('language').onclick = () => {
  language = language === 'en' ? 'zh' : 'en';
  translate();
  updateUrl();
};
byId('home').onclick = home;
byId('prev').onclick = () => show(index - 1);
byId('next').onclick = () => show((index + 1) % slides.length);
byId('toggle').onclick = () => {
  auto = !auto;
  schedule();
};
document.addEventListener('visibilitychange', () => {
  if (data) schedule();
});
document.addEventListener('keydown', event => {
  if (!data || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'ArrowRight') show(index + 1);
  if (event.key === 'ArrowLeft') show(index - 1);
  if (event.key === 'Escape') home();
});
let touch;
byId('story').addEventListener('touchstart', event => {
  touch = event.touches.length === 1 ? event.touches[0] : null;
}, { passive:true });
byId('story').addEventListener('touchend', event => {
  if (!touch) return;
  const dx = event.changedTouches[0].clientX - touch.clientX;
  const dy = event.changedTouches[0].clientY - touch.clientY;
  if (Math.abs(dx) > Math.max(55,Math.abs(dy)*1.4)) {
    show(index + (dx < 0 ? 1 : -1));
    unlockSound(event);
  }
  touch = null;
});

translate();
document.addEventListener('click', unlockSound);
document.addEventListener('keydown', unlockSound);
sky(byId('stars'));
const requestedLogin = url.searchParams.get('u')?.trim().replace(/^@/, '');
if (url.searchParams.get('community') === '1') start();
else if (validName(requestedLogin || '')) start(requestedLogin);
