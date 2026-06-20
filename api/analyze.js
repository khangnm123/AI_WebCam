export default async function handler(req, res) {
  if (req.method !== 'POST') return res.status(405).json({ error: 'Method not allowed' })

  try {
    const { detections = [] } = req.body || {}
    const apiKey = process.env.GROQ_API_KEY
    const model = process.env.GROQ_MODEL || 'llama-3.1-8b-instant'

    if (!apiKey) {
      return res.status(200).json({
        text: 'Chưa cấu hình GROQ_API_KEY. YOLO vẫn chạy trong browser, phần Groq chỉ dùng để giải thích kết quả.'
      })
    }

    const labels = detections.map(d => `${d.label} (${Math.round(d.score * 100)}%)`).join(', ') || 'không phát hiện rõ vật thể'
    const prompt = `Bạn là trợ lý phân loại rác. Kết quả YOLO: ${labels}. Hãy giải thích ngắn gọn bằng tiếng Việt: đây là loại rác gì, có tái chế được không, nên bỏ thùng nào. Không quá 120 từ.`

    const groqRes = await fetch('https://api.groq.com/openai/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        model,
        messages: [{ role: 'user', content: prompt }],
        temperature: 0.2
      })
    })

    const data = await groqRes.json()
    if (!groqRes.ok) return res.status(200).json({ text: `Groq lỗi: ${data?.error?.message || 'Không rõ lỗi'}` })

    return res.status(200).json({ text: data.choices?.[0]?.message?.content || 'Không có phản hồi.' })
  } catch (err) {
    return res.status(200).json({ text: `Lỗi phân tích Groq: ${err.message}` })
  }
}
