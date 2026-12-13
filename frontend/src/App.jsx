import { useEffect, useRef, useState } from "react"
const API_URL = (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000")
  .replace(/\/+$/, "")

const endpoint = `${API_URL}/predict`
const passageBank = [
  "Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her Wednesday at the train station.",
  "The last train left the station just before sunset. Through the window, we could see little houses and sheep in the fields.",
  "It rained all night in the village. By breakfast, the clouds had cleared and children were sailing paper boats along the side of the road.",
  "I found a photograph inside an old book. My father was standing by a blue bicycle, holding a map in one hand.",
  "Our neighbor grows tomatoes on her balcony. Every evening she waters the plants and counts how many have turned red.",
  "We reached the beach while the sand was still cool. My brother collected shells and I watched a fishing boat return to shore.",
  "At the library, a girl asked for a book about stars. The librarian showed her how to find the brightest one in the winter sky.",
  "My cat knocked a glass off the table and stared at me. I told him to apologize. He pushed the empty plate off next, so I think he appealed the decision.",
  "I bought a smart fridge to help me eat better. Last night it reminded me that I had opened the door six times. I told it to mind its own vegetables.",
  "A duck followed me into the bakery and stood in line like everyone else. When the cashier asked what he wanted, he stared at the bread. Honestly, so did I.",
]

function drawPassages(exclude = []) {
  const pool = passageBank.filter(passage => !exclude.includes(passage))
  const chosen = []
  while (chosen.length < 3) {
    const index = Math.floor(Math.random() * pool.length)
    chosen.push(pool.splice(index, 1)[0])
  }
  return chosen
}

function normalize(word) {
  return word.toLowerCase().replace(/[^a-z0-9]/g, "")
}

function followWords(expected, start, transcript) {
  const spoken = transcript.split(/\s+/).map(normalize).filter(Boolean)
  let pos = start
  for (let i = 0; i < spoken.length && pos < expected.length; i++) {
    if (spoken[i] === expected[pos]) {
      pos++
      continue
    }
    if (i + 1 === spoken.length) continue
    for (let j = pos + 1; j < Math.min(pos + 6, expected.length - 1); j++) {
      if (spoken[i] === expected[j] && spoken[i + 1] === expected[j + 1]) {
        pos = j + 2
        i++
        break
      }
    }
  }
  return pos
}

let modelPromise
function loadReader() {
  if (modelPromise) return modelPromise
  modelPromise = import("vosk-browser").then(module => new Promise((resolve, reject) => {
    const Vosk = module.default || module
    const url = new URL(import.meta.env.BASE_URL + "reading-en.tar.gz", window.location.origin)
    const model = new Vosk.Model(url.href, -1)
    let settled = false
    const timer = setTimeout(fail, 90000)
    function fail() {
      if (settled) return
      settled = true
      clearTimeout(timer)
      model.terminate()
      reject(new Error("The word tracker could not load. Check the reading model in frontend/public."))
    }
    model.on("error", fail)
    model.on("load", message => {
      if (!message.result) { fail(); return }
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve(model)
    })
  })).catch(error => {
    modelPromise = undefined
    throw error
  })
  return modelPromise
}

function trackReading(model, sampleRate, passages, onProgress, onHeard, onNotice) {
  const expected = passages.join(" ").split(/\s+/).map(normalize)
  const phrases = passages.map(text => text.split(/\s+/).map(normalize).join(" "))
  const reader = new model.KaldiRecognizer(sampleRate, JSON.stringify([...phrases, "[unk]"]))
  let committed = 0
  let displayed = 0
  let failed = false
  function update(text, final) {
    if (failed || !text) return
    const pos = followWords(expected, committed, text)
    if (final) committed = pos
    displayed = Math.max(displayed, pos)
    onProgress(displayed)
    onHeard(text)
  }
  reader.on("partialresult", message => update(message.result.partial, false))
  reader.on("result", message => update(message.result.text, true))
  function failure() {
    failed = true
    onNotice("Word tracking stopped. You can still finish and analyze this recording.")
  }
  reader.on("error", failure)
  return {
    feed(samples) {
      if (!failed) {
        try { reader.acceptWaveformFloat(samples, sampleRate) } catch { failure() }
      }
    },
    close() {
      failed = true
      reader.remove()
    },
  }
}

const workletSource = `
class MicrophoneSampler extends AudioWorkletProcessor {
  constructor() {
    super()
    this.finished = false
    this.block = new Float32Array(4096)
    this.used = 0
    this.port.onmessage = () => {
      this.finished = true
      if (this.used) this.flush()
      this.port.postMessage(null)
    }
  }
  flush() {
    const data = this.block.slice(0, this.used)
    this.port.postMessage(data, [data.buffer])
    this.used = 0
  }
  process(inputs) {
    const mono = inputs[0][0]
    if (mono && !this.finished) {
      let offset = 0
      while (offset < mono.length) {
        const n = Math.min(mono.length - offset, this.block.length - this.used)
        this.block.set(mono.subarray(offset, offset + n), this.used)
        offset += n
        this.used += n
        if (this.used === this.block.length) this.flush()
      }
    }
    return !this.finished
  }
}
registerProcessor("microphone-sampler", MicrophoneSampler)
`

function toWav(mono, sampleRate) {
  if (mono.length < Math.ceil(sampleRate * 0.025) || !mono.some(value => Math.abs(value) > 1 / 32768)) {
    throw new Error("No sound was captured. Check your microphone and record again.")
  }

  const buffer = new ArrayBuffer(44 + mono.length * 2)
  const view = new DataView(buffer)
  function writeTag(offset, tag) {
    for (let i = 0; i < tag.length; i++) view.setUint8(offset + i, tag.charCodeAt(i))
  }
  writeTag(0, "RIFF")
  view.setUint32(4, buffer.byteLength - 8, true)
  writeTag(8, "WAVE")
  writeTag(12, "fmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, sampleRate * 2, true)
  view.setUint16(32, 2, true)
  view.setUint16(34, 16, true)
  writeTag(36, "data")
  view.setUint32(40, mono.length * 2, true)
  for (let i = 0; i < mono.length; i++) {
    const value = Math.max(-1, Math.min(1, mono[i]))
    view.setInt16(44 + 2 * i, Math.round(value * (value < 0 ? 32768 : 32767)), true)
  }
  return new File([buffer], "rekaman.wav", { type: "audio/wav" })
}

async function requestLabel(file) {
  const data = new FormData()
  data.append("file", file)
  let response
  try {
    response = await fetch(endpoint, { method: "POST", body: data })
  } catch {
    throw new Error("Could not reach the prediction service. Check that the backend is running.")
  }
  const body = await response.json().catch(() => ({}))
  if (!response.ok || typeof body.predicted_label !== "string") {
    if (response.status === 400 || response.status === 422) {
      throw new Error("We could not read this audio. Try a playable MP3 or WAV with clear speech.")
    }
    throw new Error("The prediction service could not analyze this recording. Please try again.")
  }
  return body.predicted_label
}

const studioStyles = `
  :root { color-scheme: light; background: #f6f5ef; }
  html, body { width: 100%; max-width: none; min-width: 0; margin: 0; padding: 0; }
  body { display: block; }
  body > #root { box-sizing: border-box; display: block; width: 100%; max-width: none; min-height: 100vh; margin: 0; padding: 0; border: 0; text-align: left; }
  .studio, .studio * { box-sizing: border-box; }
  .studio { min-height: 100vh; background: #f6f5ef; color: #192522; font-family: "DM Sans", system-ui, sans-serif; font-weight: 400; line-height: 1.5; }
  .studio .wrap { width: 100%; max-width: none; margin: 0; padding-inline: clamp(18px, 3.5vw, 64px); }
  .studio .mast { border-bottom: 1px solid #d9dcd3; }
  .studio .brand { min-height: 69px; display: flex; align-items: center; gap: 12px; font-size: 20px; font-weight: 730; letter-spacing: -.06em; }
  .studio .soundmark { display: inline-flex; align-items: center; justify-content: center; gap: 2px; width: 34px; height: 34px; background: #233b36; color: #dcf582; border-radius: 10px; }
  .studio .soundmark i { display: block; width: 3px; height: 8px; background: currentColor; border-radius: 4px; }
  .studio .soundmark i:nth-child(2) { height: 16px; } .studio .soundmark i:nth-child(3) { height: 23px; } .studio .soundmark i:nth-child(4) { height: 12px; }
  .studio main { padding-block: clamp(28px, 5vw, 64px) 52px; }
  .studio h1 { color: #192522; font-family: "DM Serif Text", Georgia, serif; font-weight: 500; font-size: clamp(38px, 5.6vw, 79px); letter-spacing: -.058em; line-height: 1.05; margin: 0; }
  .studio h1 span { color: #668133; }
  .studio .intro { margin: 14px 0 29px; max-width: 66ch; color: #4e5d55; }
  .studio .layout { display: grid; grid-template-columns: minmax(0, 1fr) minmax(265px, .43fr); gap: 20px; align-items: start; }
  .studio h2 { color: inherit; margin: 0; font-size: 19px; font-weight: 690; letter-spacing: -.035em; line-height: 1.3; }
  .studio .reader { background: #1b302c; color: #f1f4e7; border-radius: 20px; padding: clamp(22px, 3.4vw, 45px); }
  .studio .reader-head, .studio .reader-foot, .studio .control-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .studio .reader-head { padding-bottom: 19px; border-bottom: 1px solid #455952; }
  .studio button, .studio .filepicker { font: inherit; font-size: 14px; font-weight: 650; cursor: pointer; transition: background .15s ease; }
  .studio button:focus-visible, .studio .filepicker:focus-within, .studio .switch:has(input:focus-visible) { outline: 3px solid #5c95df; outline-offset: 4px; }
  .studio button:disabled, .studio .filepicker:has(input:disabled) { opacity: .56; cursor: default; }
  .studio .shuffle { border: 1px solid #64766d; background: transparent; color: #f1f4e7; border-radius: 24px; padding: 6px 12px; display: inline-flex; gap: 6px; align-items: center; }
  .studio .shuffle span { font-size: 19px; line-height: 1; } .studio .shuffle:hover:enabled { background: #344b43; }
  .studio .reading-text { font: clamp(19px, 1.78vw, 25px)/1.53 "Spectral", Georgia, serif; color: #b6c5ba; letter-spacing: -.014em; }
  .studio .reading-text p { margin: 22px 0; }
  .studio .reading-text span { transition: color .13s ease, background-color .13s ease; }
  .studio .reading-text .spoken { color: #fff; background-color: #38625a; }
  .studio .reader-foot { flex-wrap: wrap; border-top: 1px solid #455952; padding-top: 17px; }
  .studio .switch { display: inline-flex; position: relative; align-items: center; gap: 9px; cursor: pointer; font-size: 14px; }
  .studio .switch input, .studio .filepicker input { position: absolute; width: 1px; height: 1px; opacity: 0; }
  .studio .toggle { background: #65716b; width: 32px; height: 19px; border-radius: 20px; padding: 3px; }
  .studio .toggle::after { content: ''; display: block; width: 13px; height: 13px; background: white; border-radius: 50%; }
  .studio .switch input:checked + .toggle { background: #d7ed86; }
  .studio .switch input:checked + .toggle::after { transform: translateX(13px); background: #20362d; }
  .studio .counter, .studio .status { font-size: 12px; font-variant-numeric: tabular-nums; }
  .studio .counter { color: #c5d3c8; }
  .studio .transcript, .studio .tracker-note { color: #dce6da; font-size: 14px; margin: 15px 0 0; }
  .studio .transcript b { color: #d7ed86; margin-right: 6px; }
  .studio .controls { display: grid; gap: 12px; }
  .studio .card { min-width: 0; background: #fffef9; border: 1px solid #d8dcd2; border-radius: 16px; padding: 21px; }
  .studio .card p { margin: 9px 0 15px; color: #536057; font-size: 14px; }
  .studio .indicator { height: 8px; width: 8px; border-radius: 50%; background: #a6b2a3; }
  .studio .indicator.live { background: #d14a3e; box-shadow: 0 0 0 5px #fae5df; }
  .studio .primary, .studio .secondary, .studio .filepicker { min-height: 43px; width: 100%; border-radius: 8px; display: flex; align-items: center; justify-content: center; gap: 10px; padding: 9px 15px; }
  .studio .primary { color: #203324; background: #d8ee88; border: 1px solid #c2db74; }
  .studio .primary:hover:enabled { background: #cce676; } .studio .primary.stop { background: #fce7de; color: #7c2b20; border-color: #eed1c7; }
  .studio .record-dot { width: 10px; height: 10px; border-radius: 50%; background: currentColor; }
  .studio .secondary, .studio .filepicker { position: relative; color: #2f4439; border: 1px solid #b9c5b7; background: #f7f8f1; }
  .studio .filepicker { justify-content: space-between; } .studio .filepicker:hover { background: #f0f3e9; }
  .studio .filepicker span:last-child { font-size: 18px; }
  .studio .status { display: block; color: #57655b; margin-top: 8px; }
  .studio .filename { overflow-wrap: anywhere; }
  .studio .prediction { background: #eaf0e1; border-color: #d3ddc7; }
  .studio .prediction p { margin-bottom: 0; } .studio .prediction .error { color: #893a29; }
  .studio .prediction .label-result { font: 500 34px/1.15 "DM Serif Text", Georgia, serif; color: #203d2e; text-transform: capitalize; }
  .studio .prediction .secondary { margin-top: 12px; }
  @media (max-width: 760px) { .studio .layout { grid-template-columns: 1fr; } .studio .reader { padding: 22px; } .studio .brand { min-height: 55px; } }
  @media (prefers-reduced-motion: reduce) { .studio * { transition: none !important; } }
`

export default function App() {
  const [passages, setPassages] = useState(() => drawPassages())
  const [readCount, setReadCount] = useState(0)
  const [highlight, setHighlight] = useState(true)
  const [heard, setHeard] = useState("")
  const [notice, setNotice] = useState("")
  const [phase, setPhase] = useState("idle")
  const [file, setFile] = useState(null)
  const [recorded, setRecorded] = useState(null)
  const [result, setResult] = useState("")
  const [error, setError] = useState("")
  const active = useRef(true)
  const recorder = useRef(null)
  const picker = useRef(null)
  const busy = phase !== "idle"

  useEffect(() => {
    document.title = "Accent Jaya Studio"
    active.current = true
    return () => {
      active.current = false
      recorder.current?.close()
    }
  }, [])

  async function predict(audio) {
    setPhase("predicting")
    setResult("")
    setError("")
    try {
      const label = await requestLabel(audio)
      if (active.current) setResult(label)
    } catch (err) {
      if (active.current) setError(err.message)
    } finally {
      if (active.current) setPhase("idle")
    }
  }

  async function startRecording() {
    setError("")
    setResult("")
    setPhase("permission")
    setReadCount(0)
    setNotice("")
    setHeard("")
    let tracker
    let stream
    let context
    let node
    function close() {
      tracker?.close()
      tracker = null
      stream?.getTracks().forEach(track => track.stop())
      if (node) {
        node.port.close()
        node.disconnect()
      }
      if (context && context.state !== "closed") context.close().catch(() => {})
      recorder.current = null
    }
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
        throw new Error("Open this page on localhost in Chrome or Edge to use your microphone.")
      }
      context = new AudioContext()
      await context.resume()
      let readingModel
      if (highlight) {
        setPhase("loadingReader")
        try { readingModel = await loadReader() }
        catch { if (active.current) setNotice("Word tracking is unavailable. Check reading-en.tar.gz in frontend/public. You can still record.") }
        if (!active.current) { close(); return }
        setPhase("permission")
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } })
      if (!active.current) { close(); return }

      const url = URL.createObjectURL(new Blob([workletSource], { type: "text/javascript" }))
      try {
        await context.audioWorklet.addModule(url)
      } finally {
        URL.revokeObjectURL(url)
      }
      if (!active.current) { close(); return }
      node = new AudioWorkletNode(context, "microphone-sampler", {
        channelCount: 1,
        channelCountMode: "explicit",
        outputChannelCount: [1],
      })
      const sampleRate = context.sampleRate
      if (readingModel) {
        tracker = trackReading(readingModel, sampleRate, passages, setReadCount, setHeard, setNotice)
      }
      const blocks = []
      let sampleCount = 0
      node.port.onmessage = ({ data }) => {
        if (data !== null) {
          blocks.push(data)
          sampleCount += data.length
          tracker?.feed(data)
          return
        }
        const samples = new Float32Array(sampleCount)
        let offset = 0
        for (const block of blocks) {
          samples.set(block, offset)
          offset += block.length
        }

        close()
        if (!active.current) return
        try {
          const wav = toWav(samples, sampleRate)
          setRecorded(wav)
          void predict(wav)
        } catch (err) {
          setError(err.message)
          setPhase("idle")
        }
      }
      function interrupted() {
        close()
        if (!active.current) return
        setError("The microphone disconnected. Check your input device and try again.")
        setPhase("idle")
      }
      stream.getAudioTracks()[0].onended = interrupted
      node.onprocessorerror = interrupted
      const source = context.createMediaStreamSource(stream)
      source.connect(node)
      node.connect(context.destination)
      recorder.current = { close, stop: () => node.port.postMessage("stop"), source }
      picker.current.value = ""
      setRecorded(null)
      setFile(null)
      setPhase("recording")

    } catch (err) {
      close()
      if (!active.current) return
      setError(err.name === "NotAllowedError" ? "Allow microphone access in your browser, then try again." :
        err.name === "NotFoundError" ? "No microphone found. Connect an input device and try again." : "Could not start recording. Check your microphone and try again.")
      setPhase("idle")
    }
  }

  function stopRecording() {
    if (recorder.current) {
      setPhase("processing")
      recorder.current.stop()
    }
  }

  let wordOffset = 0
  const reading = passages.map(passage => {
    const words = passage.split(/\s+/)
    const start = wordOffset
    wordOffset += words.length
    return <p key={passage}>{words.map((word, i) =>
      <span key={i} className={start + i < readCount ? "spoken" : undefined}>{word} </span>
    )}</p>
  })

  const status = {
    loadingReader: "Loading word tracker…",
    permission: "Waiting for microphone permission…",
    recording: "Recording",
    processing: "Preparing recording…",
    predicting: "Analyzing audio…",
  }[phase] || "Ready"

  function shuffle() {
    setPassages(drawPassages(passages))
    setHeard("")
    setReadCount(0)
    setNotice("")
    setResult("")
    setError("")
    setRecorded(null)
  }

  return (
    <div className="studio" lang="en">
      <style>{studioStyles}</style>
      <header className="mast">
        <div className="wrap brand">
          <span className="soundmark" aria-hidden="true"><i /><i /><i /><i /><i /></span>
          Accent Jaya Studio
        </div>
      </header>
      <main className="wrap">
        <h1>English accent detector<span aria-hidden="true">.</span></h1>
        <p className="intro">Read the passage aloud or upload a recording of yourself speaking English. The model will predict one of 13 accent labels.</p>
        <div className="layout">
          <section className="reader" aria-labelledby="passage-title">
            <div className="reader-head">
              <h2 id="passage-title">Reading passages</h2>
              <button className="shuffle" onClick={shuffle} disabled={busy}><span aria-hidden="true">⟳</span> Shuffle</button>
            </div>
            <div className="reading-text">{reading}</div>
            <div className="reader-foot">
              <label className="switch">
                <input type="checkbox" checked={highlight} disabled={busy} onChange={event => {
                  setHighlight(event.target.checked); setReadCount(0); setHeard(""); setNotice("")
                }} />
                <span aria-hidden="true" className="toggle" /> Highlight spoken words
              </label>
              {highlight && <span className="counter">{readCount} / {wordOffset} words</span>}
            </div>
            {highlight && heard && <p className="transcript"><b>Heard</b> {heard}</p>}
            {notice && <p role="status" className="tracker-note">{notice}</p>}
          </section>
          <aside className="controls" aria-label="Audio input and prediction">
            <section className="card">
              <div className="control-head"><h2>Microphone</h2><span className={'indicator ' + (phase === 'recording' ? 'live' : '')} aria-hidden="true" /></div>
              <p>Start recording, then read the passages aloud from the first word.</p>
              {phase === "recording"
                ? <button className="primary stop" onClick={stopRecording}><span aria-hidden="true">■</span> Finish &amp; analyze</button>
                : <button className="primary" disabled={busy} onClick={startRecording}><span className="record-dot" aria-hidden="true" /> Start recording</button>}
              <small role="status" className="status">{status}</small>
            </section>
            <section className="card">
              <h2>Upload audio</h2>
              <p>Use an existing MP3 or WAV recording.</p>
              <label className="filepicker">
                <input ref={picker} type="file" accept=".mp3,.wav" disabled={busy}
                  aria-label="Choose an MP3 or WAV file" onChange={event => {
                    setRecorded(null); setFile(event.target.files[0] || null); setResult(""); setError("")
                  }} />
                <span>{file ? "Change file" : "Choose file"}</span>
                <span aria-hidden="true">↑</span>
              </label>
              {file && <><p className="filename">{file.name}</p><button className="primary" disabled={busy} onClick={() => predict(file)}>Analyze file</button></>}
            </section>
            <section className={'card prediction ' + (result ? 'complete' : '')} aria-live="polite">
              <h2>Prediction</h2>
              {error ? <p role="alert" className="error">{error}</p> : result
                ? <p className="label-result">{result}</p>
                : <p>{phase === "predicting" ? "Listening to your sample…" : "Your predicted accent will appear here."}</p>}
              {recorded && error && <button className="secondary" disabled={busy} onClick={() => predict(recorded)}>Retry prediction</button>}
            </section>
          </aside>
        </div>
      </main>
    </div>
  )
}