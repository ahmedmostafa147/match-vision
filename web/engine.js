// What offside.html asks instead of the local server: see worker.js.
{
  const waiting = new Map();
  let worker, version, renewed, count = 0;
  const TEXT = { loading: "بنجهّز البرنامج على جهازك (حوالي 40 ميجا، أول مرة بس).",
    people: "بندوّر على اللاعيبة.", pitch: "بندوّر على خطوط الملعب.", ready: "" };
  const ask = (job, value, move = []) => new Promise((done, failed) => {
    if (!worker) {
      worker = new Worker("worker.js");
      worker.onmessage = ({ data }) => {
        if (data.state) return engine.onstate?.(TEXT[data.state]);
        const w = waiting.get(data.n); waiting.delete(data.n);
        if (!("error" in data)) return w.done(data.result);
        console.error(data.error); w.failed(new Error("البرنامج ما اشتغلش على المتصفح ده. جرّب Chrome على الكمبيوتر، واتأكد من النت."));
      };
    }
    waiting.set(++count, { done, failed }); worker.postMessage({ n: count, job, value }, move);
  });
  // A page left open keeps the program it began with. Before a new shot, a newer one is fetched.
  const renew = async () => {
    const r = await fetch("version.txt", { cache: "no-store" }).catch(() => null), now = r?.ok ? await r.text() : version;
    if (waiting.size) return;  // busy with the shot before: next time
    if (version && now !== version) { worker?.terminate(); worker = null; }
    version = now;
  };
  globalThis.engine = {
    most: 1920,  // pixels, the size the checks were measured on
    async picture(canvas, people) {
      const { width, height } = canvas, { data } = canvas.getContext("2d").getImageData(0, 0, width, height);
      if (people) renewed = renew();
      await renewed;  // the pictures before and after it must reach the same program
      return ask("picture", { id: crypto.getRandomValues(new Uint32Array(2)).join("-"), pixels: data, width, height, people }, [data.buffer]);
    },
    judge: async body => ask("judge", JSON.stringify(body)),
    line: async body => ask("line", JSON.stringify(body)),
    scene: async body => ask("scene", JSON.stringify(body)),
    answer: async body => ask("answer", JSON.stringify(body)),
    example: "example/",
  };
}
