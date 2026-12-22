import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const LANGS = { English: "en", Tamil: "ta", Hindi: "hi" };
const JSON_H = { "Content-Type": "application/json" };

// fetch wrapper: turns failures into { status, message }
async function call(path, opts) {
  let res;
  try {
    res = await fetch(API + path, opts);
  } catch {
    throw { status: 0, message: "Can't reach the backend. Check that uvicorn is running on port 8000." };
  }
  if (!res.ok) {
    let message = "Something went wrong. Try again.";
    try {
      const j = await res.json();
      if (typeof j.detail === "string") message = j.detail;
    } catch {}
    throw { status: res.status, message };
  }
  return res;
}

// Browsers record webm; Gemini is happier with WAV, so convert before upload.
async function toWav(blob) {
  const ctx = new AudioContext();
  const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
  await ctx.close();
  const x = buf.getChannelData(0), n = x.length, rate = buf.sampleRate;
  const v = new DataView(new ArrayBuffer(44 + n * 2));
  const str = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  str(36, "data"); v.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x[i])) * 0x7fff, true);
  return new Blob([v], { type: "audio/wav" });
}

const Icon = ({ d }) => (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"
       strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={d} /></svg>
);

export default function App() {
  const [doc, setDoc] = useState(null);
  const [msgs, setMsgs] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const [rec, setRec] = useState(false);
  const [over, setOver] = useState(false);
  const [panel, setPanel] = useState(false);
  const [cfg, setCfg] = useState({ voice: false, lang: "en", threshold: 0.6 });
  const sid = useRef(crypto.randomUUID());
  const recorder = useRef(null);
  const audio = useRef(null);
  const pick = useRef(null);
  const ta = useRef(null);
  const end = useRef(null);

  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [msgs, busy, note]);
  useEffect(() => { if (!input && ta.current) ta.current.style.height = "auto"; }, [input]);

  const fail = (text) => setMsgs((m) => [...m, { role: "err", text }]);

  async function upload(file) {
    if (!file || busy) return;
    setNote("Reading the PDF. This takes a moment.");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const d = await (await call("/upload", { method: "POST", body: fd })).json();
      sid.current = crypto.randomUUID();
      setDoc({ id: d.doc_id, name: file.name, pages: d.pages });
      setMsgs([]);
    } catch (e) { fail(e.message); }
    setNote("");
  }

  async function speak(text) {
    try {
      const res = await call("/speak", { method: "POST", headers: JSON_H, body: JSON.stringify({ text, lang: cfg.lang }) });
      audio.current?.pause();
      audio.current = new Audio(URL.createObjectURL(await res.blob()));
      await audio.current.play();
    } catch (e) { fail(e.message); }
  }

  async function send(text) {
    text = text.trim();
    if (!text || busy || !doc) return;
    setMsgs((m) => [...m, { role: "user", text }]);
    setInput("");
    setBusy(true);
    const id = crypto.randomUUID();
    const patch = (p) => setMsgs((m) => m.map((x) => (x.id === id ? { ...x, ...p } : x)));
    let answer = "";
    try {
      const res = await call("/chat/stream", {
        method: "POST", headers: JSON_H,
        body: JSON.stringify({ question: text, session_id: sid.current, doc_id: doc.id, threshold: cfg.threshold }),
      });
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "", finished = false;
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop(); // keep the unfinished line
        for (const line of lines) {
          if (!line) continue;
          const d = JSON.parse(line);
          if (d.error) throw { message: d.error };
          if (d.token) {
            if (!answer) setMsgs((m) => [...m, { id, role: "ai", text: "", streaming: true }]);
            answer += d.token;
            patch({ text: answer });
          }
          if (d.done) {
            finished = true;
            patch({ pages: d.pages, score: d.best_score, streaming: false });
          }
        }
      }
      if (!finished) throw { message: "The answer was cut off. Try again." };
      if (cfg.voice) speak(answer);
    } catch (e) {
      patch({ streaming: false });
      if (e.status === 404) setDoc(null);
      fail(e.status === 404 ? "The server no longer has this PDF. Uploads are cleared when it restarts. Add the PDF again to continue." : e.message || "Connection lost. Try again.");
    }
    setBusy(false);
  }

  async function mic() {
    if (rec) return recorder.current.stop();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream), chunks = [];
      mr.ondataavailable = (e) => chunks.push(e.data);
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        setRec(false);
        setNote("Listening to your recording");
        try {
          const fd = new FormData();
          fd.append("file", await toWav(new Blob(chunks, { type: mr.mimeType })), "voice.wav");
          const { text } = await (await call("/transcribe", { method: "POST", body: fd })).json();
          setNote("");
          text ? send(text) : fail("I couldn't hear anything. Try again, closer to the microphone.");
        } catch (e) { setNote(""); fail(e.message || "Couldn't process the recording."); }
      };
      recorder.current = mr;
      mr.start();
      setRec(true);
    } catch { fail("Microphone access is blocked. Allow it in the browser's site settings."); }
  }

  async function clear() {
    setMsgs([]);
    try { await call(`/sessions/${sid.current}`, { method: "DELETE" }); } catch {}
  }

  const status = note || (busy && msgs.at(-1)?.role !== "ai" ? "Searching the handbook" : "");
  const locked = !doc || busy || !!note;

  return (
    <div className="app">
      <header>
        <strong className="mark">Handbook</strong>
        {doc && <span className="doc" title={doc.name}>{doc.name}, {doc.pages} {doc.pages === 1 ? "page" : "pages"}</span>}
        <nav>
          {doc && <button className="quiet" disabled={busy} onClick={() => pick.current.click()}>Replace PDF</button>}
          {msgs.length > 0 && <button className="quiet" disabled={busy} onClick={clear}>Clear chat</button>}
          <button className="quiet" aria-expanded={panel} onClick={() => setPanel(!panel)}>Settings</button>
        </nav>
      </header>
      <input ref={pick} type="file" accept="application/pdf" hidden
             onChange={(e) => { upload(e.target.files[0]); e.target.value = ""; }} />

      {panel && (
        <section className="panel" aria-label="Settings">
          <label>Read answers aloud
            <input type="checkbox" checked={cfg.voice} onChange={(e) => setCfg({ ...cfg, voice: e.target.checked })} />
          </label>
          <label>Voice language
            <select value={cfg.lang} onChange={(e) => setCfg({ ...cfg, lang: e.target.value })}>
              {Object.entries(LANGS).map(([name, code]) => <option key={code} value={code}>{name}</option>)}
            </select>
          </label>
          <label><span>Answer strictness<small>Higher means it answers only when the handbook closely matches.</small></span>
            <input type="range" min="0" max="1" step="0.05" value={cfg.threshold}
                   onChange={(e) => setCfg({ ...cfg, threshold: +e.target.value })} />
          </label>
        </section>
      )}

      <main>
        {!doc && (
          <div className="start">
            {msgs.length === 0 && (<>
              <h1>What would you like to know?</h1>
              <p className="lede">Add your company handbook as a PDF, then ask about anything it covers.</p>
            </>)}
            <div className={"drop" + (over ? " over" : "")}
                 onDragOver={(e) => { e.preventDefault(); setOver(true); }}
                 onDragLeave={() => setOver(false)}
                 onDrop={(e) => { e.preventDefault(); setOver(false); upload(e.dataTransfer.files[0]); }}>
              <button className="solid" disabled={!!note} onClick={() => pick.current.click()}>Choose a PDF</button>
              <span>or drop it here</span>
            </div>
          </div>
        )}
        {doc && msgs.length === 0 && <div className="start"><h1>Ask about the handbook</h1></div>}

        {msgs.map((m, i) => (
          <div key={i} className={"msg " + (m.role === "user" ? "user" : m.role === "ai" ? "ai" : "")}>
            {m.role === "user" && <p>{m.text}</p>}
            {m.role === "err" && <p className="err" role="alert">{m.text}</p>}
            {m.role === "ai" && (<>
              <Markdown>{m.text}</Markdown>
              {m.pages?.length > 0 && (
                <p className="src" title={`Match score ${m.score?.toFixed(2)}`}>
                  Handbook, {m.pages.length > 1 ? "pages" : "page"} {m.pages.join(", ")}
                </p>
              )}
              {!m.streaming && <button className="quiet" onClick={() => speak(m.text)}>Listen</button>}
            </>)}
          </div>
        ))}
        {status && <p className="thinking" role="status">{status}</p>}
        <div ref={end} />
      </main>

      <form className="composer" onSubmit={(e) => { e.preventDefault(); send(input); }}>
        <textarea ref={ta} rows={1} value={input} disabled={!doc}
                  placeholder={doc ? "Ask about the handbook" : "Add a PDF to start"}
                  onChange={(e) => {
                    setInput(e.target.value);
                    e.target.style.height = "auto";
                    e.target.style.height = Math.min(e.target.scrollHeight, 160) + "px";
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(input); }
                  }} />
        <button type="button" className={"round" + (rec ? " live" : "")} onClick={mic} disabled={rec ? false : locked}
                aria-label={rec ? "Stop recording" : "Ask with your voice"} aria-pressed={rec}>
          <Icon d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM5 11a7 7 0 0 0 14 0M12 18v3" />
        </button>
        <button className="round solid" disabled={locked || !input.trim()} aria-label="Send">
          <Icon d="M12 19V5M6 11l6-6 6 6" />
        </button>
      </form>
    </div>
  );
}