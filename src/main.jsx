import React, { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { detectImage } from './yolo.js'
import './style.css'

function App() {
  const imgRef = useRef(null)
  const canvasRef = useRef(null)
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const [imageUrl, setImageUrl] = useState('')
  const [cameraOn, setCameraOn] = useState(false)
  const [status, setStatus] = useState('Chọn ảnh hoặc mở camera để test YOLO chạy trực tiếp trên browser.')
  const [detections, setDetections] = useState([])
  const [groqText, setGroqText] = useState('')
  const [loading, setLoading] = useState(false)

  function resetResult(message) {
    setDetections([])
    setGroqText('')
    setStatus(message)
    requestAnimationFrame(() => drawBoxes([]))
  }

  function onFileChange(e) {
    const file = e.target.files?.[0]
    if (!file) return
    if (imageUrl) URL.revokeObjectURL(imageUrl)
    setImageUrl(URL.createObjectURL(file))
    resetResult('Đã chọn ảnh. Bấm Nhận diện YOLO.')
  }

  async function openCamera() {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false
      })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream
      setCameraOn(true)
      setStatus('Camera đã mở. Bấm Chụp ảnh rồi bấm Nhận diện YOLO.')
    } catch (err) {
      setStatus('Không mở được camera: ' + err.message)
    }
  }

  function closeCamera() {
    streamRef.current?.getTracks().forEach(track => track.stop())
    streamRef.current = null
    setCameraOn(false)
    setStatus('Đã tắt camera.')
  }

  function capturePhoto() {
    const video = videoRef.current
    if (!video || !video.videoWidth) {
      setStatus('Camera chưa sẵn sàng, đợi 1-2 giây rồi chụp lại nha.')
      return
    }
    const c = document.createElement('canvas')
    c.width = video.videoWidth
    c.height = video.videoHeight
    c.getContext('2d').drawImage(video, 0, 0, c.width, c.height)
    c.toBlob(blob => {
      if (!blob) return
      if (imageUrl) URL.revokeObjectURL(imageUrl)
      setImageUrl(URL.createObjectURL(blob))
      resetResult('Đã chụp ảnh từ camera. Bấm Nhận diện YOLO.')
    }, 'image/jpeg', 0.92)
  }

  async function runDetect() {
    if (!imgRef.current || !imageUrl) {
      setStatus('Bạn chọn ảnh hoặc chụp ảnh trước nha.')
      return
    }
    try {
      setLoading(true)
      setStatus('Đang tải model ONNX và nhận diện trên browser...')
      const result = await detectImage(imgRef.current)
      setDetections(result)
      drawBoxes(result)
      setStatus(result.length ? `Phát hiện ${result.length} vật thể.` : 'Không phát hiện rõ vật thể nào.')
    } catch (err) {
      setStatus(`Lỗi YOLO: ${err.message}`)
    } finally {
      setLoading(false)
    }
  }

  function drawBoxes(items) {
    const img = imgRef.current
    const canvas = canvasRef.current
    if (!img || !canvas) return
    const ctx = canvas.getContext('2d')
    canvas.width = img.clientWidth
    canvas.height = img.clientHeight
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    const scaleX = canvas.width / (img.naturalWidth || img.width)
    const scaleY = canvas.height / (img.naturalHeight || img.height)

    ctx.lineWidth = 3
    ctx.font = '15px Arial'
    items.forEach(d => {
      const x = d.x * scaleX
      const y = d.y * scaleY
      const w = d.width * scaleX
      const h = d.height * scaleY
      const text = `${d.label} ${Math.round(d.score * 100)}%`
      ctx.strokeStyle = '#2e9f45'
      ctx.fillStyle = '#2e9f45'
      ctx.strokeRect(x, y, w, h)
      const tw = ctx.measureText(text).width + 10
      ctx.fillRect(x, Math.max(0, y - 24), tw, 22)
      ctx.fillStyle = 'white'
      ctx.fillText(text, x + 5, Math.max(15, y - 8))
    })
  }

  async function explainWithGroq() {
    try {
      setGroqText('Đang nhờ Groq giải thích...')
      const res = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ detections })
      })
      const raw = await res.text()
      let data = {}
      try { data = raw ? JSON.parse(raw) : {} } catch { throw new Error(raw || 'API trả về rỗng') }
      if (!res.ok) throw new Error(data.error || raw || `HTTP ${res.status}`)
      setGroqText(data.text || 'Không có phản hồi.')
    } catch (err) {
      setGroqText(`Lỗi Groq: ${err.message}\n\nNếu chạy local, hãy dùng: vercel dev, không dùng npm run dev khi test API Groq.`)
    }
  }

  return (
    <div className="page">
      <div className="card">
        <h1>WasteAI YOLO Browser</h1>
        <p className="sub">YOLO ONNX chạy trực tiếp trên trình duyệt, Vercel chỉ host website.</p>

        <label className="label">Upload ảnh rác</label>
        <input className="file" type="file" accept="image/*" onChange={onFileChange} />

        <div className="cameraBox">
          <div className="cameraActions">
            <button className="small" onClick={openCamera} disabled={cameraOn}>Mở camera</button>
            <button className="small" onClick={capturePhoto} disabled={!cameraOn}>Chụp ảnh</button>
            <button className="small danger" onClick={closeCamera} disabled={!cameraOn}>Tắt camera</button>
          </div>
          <video ref={videoRef} className={cameraOn ? 'video show' : 'video'} autoPlay playsInline muted />
        </div>

        <button onClick={runDetect} disabled={loading}>{loading ? 'Đang nhận diện...' : 'Nhận diện YOLO'}</button>
        <button className="secondary" onClick={explainWithGroq} disabled={!detections.length}>Groq giải thích kết quả</button>

        <div className="status">{status}</div>

        {imageUrl && (
          <div className="preview">
            <img ref={imgRef} src={imageUrl} onLoad={() => drawBoxes(detections)} />
            <canvas ref={canvasRef} />
          </div>
        )}

        {!!detections.length && (
          <div className="result">
            <h3>Kết quả YOLO</h3>
            {detections.map((d, i) => (
              <div key={i} className="row">{d.label} — {Math.round(d.score * 100)}%</div>
            ))}
          </div>
        )}

        {groqText && <div className="result"><h3>Groq</h3><p>{groqText}</p></div>}
      </div>
    </div>
  )
}

createRoot(document.getElementById('root')).render(<App />)
