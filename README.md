# WasteAI YOLO Browser Complete

App demo nhận diện vật thể bằng YOLOv8 ONNX chạy trực tiếp trên browser, deploy được lên Vercel.

## Chạy local

```powershell
npm install
npm run dev
```

Mở: http://localhost:5173

Lưu ý: `npm run dev` chỉ test YOLO/camera. Muốn test API Groq local thì dùng:

```powershell
npm install -g vercel
vercel dev
```

Mở: http://localhost:3000

## Thêm model ONNX

Export YOLOv8n ONNX:

```powershell
py -m pip install --upgrade ultralytics onnx onnxruntime
py -c "from ultralytics import YOLO; model=YOLO('yolov8n.pt'); model.export(format='onnx', imgsz=640, opset=12)"
```

Copy file `yolov8n.onnx` vào:

```text
public/models/best.onnx
```

## File .env

Tạo `.env` ở thư mục gốc:

```env
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=llama-3.1-8b-instant
```

Không commit `.env` lên GitHub.

## Deploy Vercel

Root Directory: `./`
Build Command: `npm run build`
Output Directory: `dist`

Trong Vercel → Settings → Environment Variables thêm:

```text
GROQ_API_KEY
GROQ_MODEL
```

## Tính năng

- Upload ảnh.
- Mở camera.
- Chụp ảnh từ camera.
- YOLO ONNX chạy trên browser bằng `onnxruntime-web`.
- Groq giải thích kết quả qua `/api/analyze`.
