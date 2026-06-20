import * as ort from 'onnxruntime-web'

// COCO labels. Nếu train model rác riêng thì sửa mảng này đúng thứ tự class trong dataset.yaml
export const DEFAULT_LABELS = [
  'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat','traffic light',
  'fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse','sheep','cow',
  'elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie','suitcase','frisbee',
  'skis','snowboard','sports ball','kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket','bottle',
  'wine glass','cup','fork','knife','spoon','bowl','banana','apple','sandwich','orange',
  'broccoli','carrot','hot dog','pizza','donut','cake','chair','couch','potted plant','bed',
  'dining table','toilet','tv','laptop','mouse','remote','keyboard','cell phone','microwave','oven',
  'toaster','sink','refrigerator','book','clock','vase','scissors','teddy bear','hair drier','toothbrush'
]

const MODEL_URL = '/models/best.onnx'
const INPUT_SIZE = 640
let session = null

export async function checkModelExists() {
  const res = await fetch(MODEL_URL, { method: 'HEAD' })
  return res.ok
}

export async function loadYoloModel() {
  if (session) return session

  const exists = await checkModelExists()
  if (!exists) {
    throw new Error('Chưa thấy public/models/best.onnx. Hãy copy model ONNX vào đúng thư mục này.')
  }

  ort.env.wasm.numThreads = 1
  ort.env.wasm.simd = true
  session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all'
  })
  return session
}

export async function detectImage(imageEl, labels = DEFAULT_LABELS) {
  const s = await loadYoloModel()
  const { tensor, ratio, padX, padY } = imageToTensor(imageEl)
  const inputName = s.inputNames[0]
  const feeds = { [inputName]: tensor }
  const results = await s.run(feeds)
  const output = results[s.outputNames[0]]

  return postprocess(output, imageEl.naturalWidth || imageEl.width, imageEl.naturalHeight || imageEl.height, ratio, padX, padY, labels)
}

function imageToTensor(imageEl) {
  const srcW = imageEl.naturalWidth || imageEl.width
  const srcH = imageEl.naturalHeight || imageEl.height
  const ratio = Math.min(INPUT_SIZE / srcW, INPUT_SIZE / srcH)
  const newW = Math.round(srcW * ratio)
  const newH = Math.round(srcH * ratio)
  const padX = Math.floor((INPUT_SIZE - newW) / 2)
  const padY = Math.floor((INPUT_SIZE - newH) / 2)

  const canvas = document.createElement('canvas')
  canvas.width = INPUT_SIZE
  canvas.height = INPUT_SIZE
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = 'rgb(114,114,114)'
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE)
  ctx.drawImage(imageEl, padX, padY, newW, newH)

  const imageData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data
  const input = new Float32Array(1 * 3 * INPUT_SIZE * INPUT_SIZE)

  for (let y = 0; y < INPUT_SIZE; y++) {
    for (let x = 0; x < INPUT_SIZE; x++) {
      const i = (y * INPUT_SIZE + x) * 4
      const p = y * INPUT_SIZE + x
      input[p] = imageData[i] / 255
      input[INPUT_SIZE * INPUT_SIZE + p] = imageData[i + 1] / 255
      input[2 * INPUT_SIZE * INPUT_SIZE + p] = imageData[i + 2] / 255
    }
  }

  return {
    tensor: new ort.Tensor('float32', input, [1, 3, INPUT_SIZE, INPUT_SIZE]),
    ratio,
    padX,
    padY
  }
}

function postprocess(output, imgW, imgH, ratio, padX, padY, labels) {
  const data = output.data
  const dims = output.dims
  let rows, cols, get

  // YOLOv8 thường output [1, 84, 8400]. Một số export là [1, 8400, 84]
  if (dims.length === 3 && dims[1] < dims[2]) {
    cols = dims[1]
    rows = dims[2]
    get = (r, c) => data[c * rows + r]
  } else if (dims.length === 3) {
    rows = dims[1]
    cols = dims[2]
    get = (r, c) => data[r * cols + c]
  } else {
    throw new Error(`Output model chưa hỗ trợ dims=${JSON.stringify(dims)}`)
  }

  const boxes = []
  const scoreThreshold = 0.25

  for (let r = 0; r < rows; r++) {
    const cx = get(r, 0)
    const cy = get(r, 1)
    const w = get(r, 2)
    const h = get(r, 3)

    let bestScore = 0
    let classId = 0
    for (let c = 4; c < cols; c++) {
      const score = get(r, c)
      if (score > bestScore) {
        bestScore = score
        classId = c - 4
      }
    }

    if (bestScore < scoreThreshold) continue

    let x1 = (cx - w / 2 - padX) / ratio
    let y1 = (cy - h / 2 - padY) / ratio
    let x2 = (cx + w / 2 - padX) / ratio
    let y2 = (cy + h / 2 - padY) / ratio

    x1 = Math.max(0, Math.min(imgW, x1))
    y1 = Math.max(0, Math.min(imgH, y1))
    x2 = Math.max(0, Math.min(imgW, x2))
    y2 = Math.max(0, Math.min(imgH, y2))

    boxes.push({
      x: x1,
      y: y1,
      width: x2 - x1,
      height: y2 - y1,
      score: bestScore,
      classId,
      label: labels[classId] || `class_${classId}`
    })
  }

  return nms(boxes, 0.45).slice(0, 50)
}

function nms(boxes, iouThreshold) {
  boxes.sort((a, b) => b.score - a.score)
  const selected = []
  while (boxes.length) {
    const current = boxes.shift()
    selected.push(current)
    boxes = boxes.filter(box => iou(current, box) < iouThreshold)
  }
  return selected
}

function iou(a, b) {
  const x1 = Math.max(a.x, b.x)
  const y1 = Math.max(a.y, b.y)
  const x2 = Math.min(a.x + a.width, b.x + b.width)
  const y2 = Math.min(a.y + a.height, b.y + b.height)
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const areaA = a.width * a.height
  const areaB = b.width * b.height
  return inter / (areaA + areaB - inter + 1e-6)
}
