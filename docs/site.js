const $ = (id) => document.getElementById(id);
let task = "mug";
const trial = $("trial"),
  seek = $("seek"),
  play = $("play");
const figures = [...document.querySelectorAll(".pair figure")];
const instructions = {
  mug: "Put the yellow and white mug in the microwave and close it.",
  book: "Pick up the book and place it in the back compartment of the caddy.",
  pots: "Put both moka pots on the stove.",
  basket: "Put both the alphabet soup and the tomato sauce in the basket.",
  stove: "Turn on the stove and put the moka pot on it.",
};
let urls = [];
let startWhenReady = false;
let view = "layer",
  tracks = [],
  frame = 160,
  playing = false,
  epoch = 0;
const fps = () => (view === "alarm" ? 10 : 8);
const last = () => Number(seek.max);
const rate = () => Number($("speed").value);
const alarm = () => tracks[1]?.run.alarm;
function update() {
  seek.value = frame;
  $("time").textContent = frame + 1 + " / " + (last() + 1);
  seek.setAttribute("aria-valuetext", "Frame " + (frame + 1));
  for (const { run, label } of tracks) {
    const alert = run.alarm != null && frame >= run.alarm;
    label.classList.toggle("alert", alert);
    label.textContent = alert
      ? "Alarm · frame " + (run.alarm + 1)
      : frame >= run.frames - 1
        ? "Trial complete"
        : "Frame " + (frame + 1);
  }
}
function position(track) {
  const { video, run } = track;
  if (!video.readyState) return;
  video.currentTime = (Math.min(frame, run.frames - 1) + 0.2) / fps();
}
function move(value) {
  frame = Math.max(0, Math.min(last(), Math.floor(value)));
  tracks.forEach(position);
  update();
}
function pause() {
  playing = false;
  tracks.forEach((t) => t.video.pause());
  play.setAttribute("aria-label", frame >= last() ? "Replay" : "Play");
  play.querySelector("path").setAttribute("d", "M7 4v16l13-8Z");
}
function sync() {
  if (!playing) return;
  const master = tracks[tracks.length - 1].video;
  frame = Math.min(last(), Math.floor(master.currentTime * fps() + 0.001));
  if (master.ended) {
    frame = last();
    pause();
  }
  for (const t of tracks.slice(0, -1)) {
    if (frame >= t.run.frames) {
      if (!t.video.paused) {
        t.video.pause();
        position(t);
      }
    } else if (
      !t.video.seeking &&
      Math.abs(t.video.currentTime * fps() - frame) > 2
    ) {
      position(t);
    }
  }
  update();
  if (playing) requestAnimationFrame(sync);
}
async function start() {
  if (playing || play.disabled) return;
  film.pause();
  if (frame >= last()) move(0);
  const token = epoch;
  playing = true;
  play.setAttribute("aria-label", "Pause");
  play.querySelector("path").setAttribute("d", "M5 4h5v16H5zM14 4h5v16h-5z");
  try {
    await Promise.all(
      tracks.map(({ video, run }) => {
        video.playbackRate = (rate() * 10) / fps();
        if (frame < run.frames - 1) return video.play();
      }),
    );
    if (token === epoch && playing) requestAnimationFrame(sync);
  } catch (error) {
    if (token === epoch && playing) {
      pause();
      $("hint").textContent =
        "Playback paused. Press play to resume or open the recordings on GitHub.";
    }
  }
}
function toggle() {
  if (playing) pause();
  else start();
}
function load(reset = false) {
  const resume = playing && !reset;
  startWhenReady = false;
  epoch++;
  pause();
  if (reset) frame = 0;
  $("hint").textContent = "";
  trial.hidden = task !== "pots";
  const suffix = trial.hidden ? "1" : trial.value;
  const ids = [task + "-success1", task + "-failure" + suffix].filter(
    (id) => runs[id],
  );
  tracks = ids.map((id, index) => {
    const video = figures[index].querySelector("video");
    return {
      video,
      id,
      run: runs[id],
      label: figures[index].querySelector(".status"),
    };
  });
  figures[1].hidden = tracks.length === 1;
  document
    .querySelector(".pair")
    .classList.toggle("single", tracks.length === 1);
  $("jump").hidden = alarm() == null;
  $("instruction").textContent = instructions[task];
  $("note").textContent =
    tracks.length === 1
      ? "Only a successful example is shown for this task."
      : "";
  seek.max = Math.max(...tracks.map((t) => t.run.frames)) - 1;
  const token = epoch;
  play.disabled = true;
  seek.disabled = true;
  $("hint").textContent = "Loading recordings…";
  urls.forEach((url) => URL.revokeObjectURL(url));
  urls = [];
  const loadVideo = async (t) => {
    const v = t.video;
    v.removeAttribute("poster");
    if (task === "mug" && view === "layer") v.poster = "media/" + t.id + ".jpg";
    v.onclick = toggle;
    const src = "media/" + t.id + "-" + view + ".mp4";
    // Each clip is small. Blob-backed playback also supports accurate seeking
    // on static hosts that do not honor byte-range requests.
    let url = src;
    if (location.protocol !== "file:") {
      const response = await fetch(src);
      if (!response.ok) throw Error("Missing recording");
      const data = await response.blob();
      if (token !== epoch) return;
      url = URL.createObjectURL(data);
      urls.push(url);
    }
    return new Promise((resolve, reject) => {
      v.onloadedmetadata = () => {
        if (token === epoch) {
          position(t);
          v.playbackRate = (rate() * 10) / fps();
        }
        resolve();
      };
      v.onerror = reject;
      v.src = url;
      v.load();
    });
  };
  update();
  Promise.all(tracks.map(loadVideo))
    .then(() => {
      if (token !== epoch) return;
      play.disabled = seek.disabled = false;
      $("hint").textContent = "";
      if (resume || startWhenReady) {
        startWhenReady = false;
        start();
      }
    })
    .catch(() => {
      if (token !== epoch) return;
      pause();
      $("hint").textContent =
        "This recording could not load. Retry by switching views or open the video on GitHub.";
    });
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.onclick = () => {
    if (view === button.dataset.view) return;
    view = button.dataset.view;
    document
      .querySelectorAll("[data-view]")
      .forEach((b) => b.setAttribute("aria-pressed", b === button));
    load();
  };
}
for (const card of document.querySelectorAll("[data-task]")) {
  card.onclick = () => {
    const next = card.dataset.task;
    if (next === task) return;
    task = next;
    trial.value = "1";
    $("caseTitle").textContent = card
      .querySelector("span")
      .firstChild.textContent.trim();
    document
      .querySelectorAll("[data-task]")
      .forEach((el) => el.setAttribute("aria-pressed", el === card));
    load(true);
    startWhenReady = !matchMedia("(prefers-reduced-motion: reduce)").matches;
  };
}
trial.onchange = () => {
  load(true);
  startWhenReady = !matchMedia("(prefers-reduced-motion: reduce)").matches;
};
play.onclick = toggle;
seek.oninput = () => {
  pause();
  move(Number(seek.value));
};
$("speed").onchange = () =>
  tracks.forEach((t) => (t.video.playbackRate = (rate() * 10) / fps()));
$("jump").onclick = () => {
  pause();
  startWhenReady = false;
  frame = alarm();
  if (view !== "alarm") document.querySelector("[data-view=alarm]").click();
  else move(frame);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
load();
$("bib").textContent = `@article{shen2026trace,
  title = {TRACE: Tracking Intra- and Inter-Chunk Evolution via Action-to-Action Attention for VLA Failure Detection},
  author = {Shen, Mingxiang and Lyu, Tianhao and Fu, Yutong and Chen, Yuting and Li, Qingchen and Ding, Guanglei and Chen, Jiajia and Zhang, Yijia and He, Guanghui and Xu, Ningyi},
  journal = {arXiv preprint arXiv:2612.06941},
  year = {2026},
  doi = {10.48550/arXiv.2612.06941}
}`;
for (const b of document.querySelectorAll(".copy")) {
  const title = b.textContent;
  b.onclick = async () => {
    const code = b.previousElementSibling;
    try {
      await navigator.clipboard.writeText(code.textContent);
      b.textContent = "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      b.textContent = "Selected for copying";
    }
    setTimeout(() => (b.textContent = title), 1800);
  };
}

// The opening film keeps all 520 original frames in order, encoded at 30 fps.
const film = $("film");
const previewRun = runs["mug-failure1"];
const previewPlay = $("filmPlay");
function paintFilm() {
  const index = Math.min(
    previewRun.frames - 1,
    Math.floor(film.currentTime * 30 + 0.001),
  );
  const detected = index >= previewRun.alarm;
  $("filmSeek").value = index;
  $("frameNo").textContent = String(index + 1).padStart(3, "0") + " / 520";
  $("signal").textContent = detected ? "Alarm" : "Monitoring";
  document.querySelector(".stage").classList.toggle("alarmed", detected);
}
function paintPlay() {
  previewPlay.setAttribute(
    "aria-label",
    film.paused ? "Play preview" : "Pause preview",
  );
  previewPlay
    .querySelector("path")
    .setAttribute(
      "d",
      film.paused ? "M7 4v16l13-8Z" : "M5 4h5v16H5zM14 4h5v16h-5z",
    );
}
function seekFilm(i) {
  film.pause();
  film.currentTime = (Number(i) + 0.2) / 30;
  paintFilm();
}
film.onplay = film.onpause = paintPlay;
film.ontimeupdate = film.onseeked = paintFilm;
if ("requestVideoFrameCallback" in film) {
  const tick = () => {
    paintFilm();
    film.requestVideoFrameCallback(tick);
  };
  film.requestVideoFrameCallback(tick);
}
previewPlay.onclick = film.onclick = () => {
  if (film.paused) {
    pause();
    film.play().catch(paintPlay);
  } else film.pause();
};
$("filmSeek").oninput = () => seekFilm($("filmSeek").value);
$("toAlarm").onclick = () => seekFilm(previewRun.alarm);
async function prepareFilm() {
  const source = film.dataset.src;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  previewPlay.disabled = $("filmSeek").disabled = $("toAlarm").disabled = true;
  film.onloadedmetadata = () => {
    previewPlay.disabled =
      $("filmSeek").disabled =
      $("toAlarm").disabled =
        false;
    if (reduced) seekFilm(174);
    else if (!playing && film.getBoundingClientRect().bottom > 0)
      film.play().catch(paintPlay);
  };
  try {
    if (location.protocol === "file:") {
      film.src = source;
      return;
    }
    const response = await fetch(source);
    if (!response.ok) throw Error("Preview unavailable");
    film.src = URL.createObjectURL(await response.blob());
  } catch {
    film.src = source;
  }
}
prepareFilm();
new IntersectionObserver((entries) => {
  if (!entries[0].isIntersecting) film.pause();
}).observe(film);

// Within-setting comparisons from Tables 1, 4 and 5. All bars start at zero.
const comparisons = {
  pi0: {
    source: "Table 1 · LIBERO-10, unseen tasks · π₀",
    rows: [
      ["TRACE", 0.975],
      ["TDQC LSTM", 0.838],
      ["FIPER", 0.807],
      ["Mahalanobis", 0.774],
      ["SAFE LSTM", 0.685],
      ["TDQC MLP", 0.668],
      ["Cosine k-NN", 0.604],
    ],
  },
  pi05: {
    source: "Table 1 · LIBERO-10, unseen tasks · π₀.₅",
    rows: [
      ["TRACE", 0.964],
      ["TDQC LSTM", 0.897],
      ["FIPER", 0.826],
      ["TDQC MLP", 0.754],
      ["Mahalanobis", 0.706],
      ["SAFE LSTM", 0.681],
      ["Cosine k-NN", 0.457],
    ],
  },
  rhino: {
    source: "Table 4 · LIBERO-10, unseen tasks · RhinoVLA",
    rows: [
      ["FIPER", 0.971],
      ["Cosine k-NN", 0.969],
      ["TRACE", 0.966],
      ["SAFE LSTM", 0.959],
      ["TDQC LSTM", 0.945],
      ["TDQC MLP", 0.872],
      ["Mahalanobis", 0.844],
    ],
  },
  real: {
    source: "Table 5 · AgiBot, 30 held-out trajectories · π₀.₅",
    rows: [
      ["TRACE", 0.995],
      ["TDQC MLP", 0.944],
      ["SAFE", 0.939],
      ["FIPER-RND", 0.817],
      ["Mahalanobis", 0.688],
      ["FIPER-AND", 0.663],
      ["FIPER-ACE", 0.503],
      ["Cosine k-NN", 0.5],
      ["TDQC LSTM", 0.476],
    ],
  },
};
function plot(policy) {
  const { source, rows } = comparisons[policy];
  $("bars").replaceChildren();
  for (const [name, value] of rows) {
    const line = document.createElement("div");
    line.className = name === "TRACE" ? "bar trace" : "bar";
    const label = document.createElement("span");
    label.textContent = name;
    const track = document.createElement("span");
    const fill = document.createElement("i");
    fill.style.width = value * 100 + "%";
    track.append(fill);
    const score = document.createElement("span");
    score.textContent = value.toFixed(3);
    line.append(label, track, score);
    $("bars").append(line);
  }
  $("plotSource").textContent = source + " · AUC scale 0–1";
  document
    .querySelectorAll("[data-policy]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", b.dataset.policy === policy),
    );
}
document
  .querySelectorAll("[data-policy]")
  .forEach((b) => (b.onclick = () => plot(b.dataset.policy)));
plot("pi05");
