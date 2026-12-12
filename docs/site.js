const $ = id => document.getElementById(id);
const task = $('task'), trial = $('trial'), seek = $('seek'), play = $('play');
const figures = [...document.querySelectorAll('figure')];
const instructions = {
  mug: 'Put the yellow and white mug in the microwave and close it.',
  book: 'Pick up the book and place it in the back compartment of the caddy.',
  pots: 'Put both moka pots on the stove.',
  basket: 'Put both the alphabet soup and the tomato sauce in the basket.',
  stove: 'Turn on the stove and put the moka pot on it.'
};
let urls = [];
let view = 'layer', tracks = [], frame = 160, playing = false, epoch = 0;
const fps = () => view === 'alarm' ? 10 : 8;
const last = () => Number(seek.max);
const rate = () => Number($('speed').value);
const alarm = () => tracks[1]?.run.alarm;
function update() {
  seek.value = frame;
  $('time').textContent = (frame + 1) + ' / ' + (last() + 1);
  seek.setAttribute('aria-valuetext', 'Frame ' + (frame + 1));
  for (const {run, label} of tracks) {
    const alert = run.alarm != null && frame >= run.alarm;
    label.classList.toggle('alert', alert);
    label.textContent = alert ? 'Alarm · frame ' + (run.alarm + 1)
      : frame >= run.frames - 1 ? 'Trial complete' : 'Frame ' + (frame + 1);
  }
}
function position(track) {
  const {video, run} = track;
  if (!video.readyState) return;
  video.currentTime = (Math.min(frame, run.frames - 1) + .2) / fps();
}
function move(value) {
  frame = Math.max(0, Math.min(last(), Math.floor(value)));
  tracks.forEach(position);
  update();
}
function pause() {
  playing = false;
  tracks.forEach(t => t.video.pause());
  play.setAttribute('aria-label', frame >= last() ? 'Replay' : 'Play');
  play.querySelector('path').setAttribute('d', 'M7 4v16l13-8Z');
}
function sync() {
  if (!playing) return;
  const master = tracks[tracks.length - 1].video;
  frame = Math.min(last(), Math.floor(master.currentTime * fps() + .001));
  if (master.ended) {
    frame = last();
    pause();
  }
  for (const t of tracks.slice(0, -1)) {
    if (frame >= t.run.frames) {
      if (!t.video.paused) { t.video.pause(); position(t); }
    } else if (!t.video.seeking && Math.abs(t.video.currentTime * fps() - frame) > 2) {
      position(t);
    }
  }
  update();
  if (playing) requestAnimationFrame(sync);
}
async function start() {
  if (playing || play.disabled) return;
  if (frame >= last()) move(0);
  const token = epoch;
  playing = true;
  play.setAttribute('aria-label', 'Pause');
  play.querySelector('path').setAttribute('d', 'M5 4h5v16H5zM14 4h5v16h-5z');
  try {
    await Promise.all(tracks.map(({video, run}) => {
      video.playbackRate = rate() * 10 / fps();
      if (frame < run.frames - 1) return video.play();
    }));
    if (token === epoch && playing) requestAnimationFrame(sync);
  } catch (error) {
    if (token === epoch && playing) {
      pause();
      $('hint').textContent = 'Playback paused. Press play to resume or open the recordings on GitHub.';
    }
  }
}
function toggle() { if (playing) pause(); else start(); }
function load(reset = false) {
  const resume = playing && !reset;
  epoch++;
  pause();
  if (reset) frame = 0;
  $('hint').textContent = '';
  trial.hidden = task.value !== 'pots';
  const suffix = trial.hidden ? '1' : trial.value;
  const ids = [task.value + '-success1', task.value + '-failure' + suffix].filter(id => runs[id]);
  tracks = ids.map((id, index) => {
    const video = figures[index].querySelector('video');
    return {video, id, run:runs[id], label:figures[index].querySelector('.status')};
  });
  figures[1].hidden = tracks.length === 1;
  document.querySelector('.pair').classList.toggle('single', tracks.length === 1);
  $('jump').hidden = alarm() == null;
  $('instruction').textContent = instructions[task.value];
  $('note').textContent = tracks.length === 1 ? 'Only a successful example is shown for this task.' : '';
  seek.max = Math.max(...tracks.map(t => t.run.frames)) - 1;
  const token = epoch;
  play.disabled = true;
  seek.disabled = true;
  $('hint').textContent = 'Loading recordings…';
  urls.forEach(url => URL.revokeObjectURL(url));
  urls = [];
  const loadVideo = async t => {
    const v = t.video;
    v.removeAttribute('poster');
    if (task.value === 'mug' && view === 'layer') v.poster = 'media/' + t.id + '.jpg';
    v.onclick = toggle;
    const src = 'media/' + t.id + '-' + view + '.mp4';
    // Each clip is small. Blob-backed playback also supports accurate seeking
    // on static hosts that do not honor byte-range requests.
    let url = src;
    if (location.protocol !== 'file:') {
      const response = await fetch(src);
      if (!response.ok) throw Error('Missing recording');
      const data = await response.blob();
      if (token !== epoch) return;
      url = URL.createObjectURL(data);
      urls.push(url);
    }
    return new Promise((resolve, reject) => {
      v.onloadedmetadata = () => {
        if (token === epoch) {
          position(t);
          v.playbackRate = rate() * 10 / fps();
        }
        resolve();
      };
      v.onerror = reject;
      v.src = url;
      v.load();
    });
  };
  update();
  Promise.all(tracks.map(loadVideo)).then(() => {
    if (token !== epoch) return;
    play.disabled = seek.disabled = false;
    $('hint').textContent = '';
    if (resume) start();
  }).catch(() => {
    if (token !== epoch) return;
    pause();
    $('hint').textContent = 'This recording could not load. Retry by switching views or open the video on GitHub.';
  });
}
for (const button of document.querySelectorAll('[data-view]')) {
  button.onclick = () => {
    if (view === button.dataset.view) return;
    view = button.dataset.view;
    document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b === button));
    load();
  };
}
task.onchange = () => { trial.value = '1'; load(true); };
trial.onchange = () => load(true);
play.onclick = toggle;
seek.oninput = () => { pause(); move(Number(seek.value)); };
$('speed').onchange = () => tracks.forEach(t => t.video.playbackRate = rate() * 10 / fps());
$('jump').onclick = () => { pause(); frame = alarm(); if (view !== 'alarm') document.querySelector('[data-view=alarm]').click(); else move(frame); };
document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
load();
$('bib').textContent = `@article{shen2026trace,
  title = {TRACE: Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection},
  author = {Shen, Mingxiang and Lyu, Tianhao and Fu, Yutong and Chen, Yuting and Li, Qingchen and Ding, Guanglei and Chen, Jiajia and Zhang, Yijia and He, Guanghui and Xu, Ningyi},
  journal = {arXiv preprint arXiv:2612.06941},
  year = {2026},
  doi = {10.48550/arXiv.2612.06941}
}`;
for (const b of document.querySelectorAll('.copy')) {
  const title = b.textContent;
  b.onclick = async () => {
    const code = b.previousElementSibling;
    try { await navigator.clipboard.writeText(code.textContent); b.textContent = 'Copied'; }
    catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const sel = window.getSelection();
      sel.removeAllRanges(); sel.addRange(range);
      b.textContent = 'Selected for copying';
    }
    setTimeout(() => b.textContent = title, 1800);
  };
}
