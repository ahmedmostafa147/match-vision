// The program of the public page: our own Python files (Pyodide) and YOLO (ONNX Runtime), both
// inside the visitor's browser. No picture is sent anywhere.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.5/full/", ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const FILES = ["pitch.py", "detection/onnx.py", "offside/marks.py", "offside/paint.py", "offside/referee.py",
  "offside/camera.py", "offside/scene.py", "bridge.py"];
const say = state => postMessage({ state });
let ready, network, turn = Promise.resolve();

async function start() {
  say("loading");
  importScripts(PYODIDE + "pyodide.js", ORT + "ort.wasm.min.js");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  network = ort.InferenceSession.create("yolo11n.onnx", { executionProviders: ["wasm"] });
  network.catch(() => {});  // the error is met where it is awaited
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage(["numpy", "opencv-python", "pydantic"], { messageCallback() {} });
  for (const folder of ["detection", "offside"]) py.FS.mkdirTree("/home/pyodide/match_vision/" + folder);
  for (const name of FILES) {
    const r = await fetch("match_vision/" + name, { cache: "no-cache" });
    if (!r.ok) throw new Error(name);
    py.FS.writeFile("/home/pyodide/match_vision/" + name, await r.text());
  }
  return py.pyimport("match_vision.bridge");
}

async function picture({ id, pixels, width, height, people }) {
  const python = await ready;
  python.add(id, pixels, width, height);
  if (!people) return id;
  const net = await network;
  say("people");
  const input = python.network_input(id), buffer = input.getBuffer("f32");
  const tensor = new ort.Tensor("float32", buffer.data.slice(), buffer.shape);
  buffer.release(); input.destroy();
  const out = (await net.run({ [net.inputNames[0]]: tensor }))[net.outputNames[0]];
  python.network_output(id, out.data, out.dims[1], out.dims[2]);
  return id;
}

const ask = name => async text => JSON.parse((await ready)[name](text));
const jobs = { picture, scene: async text => { await ready; say("pitch"); return ask("scene")(text); }, answer: ask("tap"), judge: ask("judge"), line: ask("line") };
onmessage = ({ data: { n, job, value } }) => {
  ready ??= start();
  turn = turn.then(async () => {  // one after the other: a judgement waits for its pictures
    try { const result = await jobs[job](value); say("ready"); postMessage({ n, result }); }
    catch (e) { say("ready"); postMessage({ n, error: String(e?.message ?? e) }); }
  });
};
