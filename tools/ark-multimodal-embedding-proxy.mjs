import http from 'node:http'
import fs from 'node:fs'

const DEFAULT_PORT = 7871
const DEFAULT_ARK_BASE_URL = 'https://ark.cn-beijing.volces.com/api/plan/v3'
const DEFAULT_MODEL = 'doubao-embedding-vision-251215'
const SIGHTFLOW_SETTINGS = '/home/ubuntu/.config/sightflow-desktop-agent/settings.json'

const port = Number(process.env.PORT || process.env.ARK_EMBEDDING_PROXY_PORT || DEFAULT_PORT)
const arkBaseUrl = trimTrailingSlash(process.env.ARK_BASE_URL || DEFAULT_ARK_BASE_URL)
const apiKey = process.env.ARK_API_KEY || readSightFlowApiKey()
const configuredEmbeddingModel = normalizeEmbeddingModel(
  process.env.ARK_EMBEDDING_MODEL || readSightFlowEmbeddingModel()
)

if (!apiKey) {
  console.error('Missing ARK_API_KEY. Set it in env or configure SightFlow first.')
  process.exit(1)
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'GET' && req.url === '/health') {
      sendJson(res, 200, { ok: true })
      return
    }

    if (req.method !== 'POST' || !req.url?.endsWith('/embeddings')) {
      sendJson(res, 404, { error: { message: 'not_found' } })
      return
    }

    const body = JSON.parse(await readBody(req))
    const model = configuredEmbeddingModel || normalizeEmbeddingModel(body.model) || DEFAULT_MODEL
    const inputs = normalizeInputs(body.input)
    if (inputs.length === 0) {
      sendJson(res, 400, { error: { message: 'input is required' } })
      return
    }

    const embeddings = []
    let totalTokens = 0
    for (let index = 0; index < inputs.length; index += 1) {
      const text = inputs[index]
      const arkJson = await requestArkEmbedding({ model, text })
      const embedding = arkJson?.data?.embedding
      if (!Array.isArray(embedding)) {
        throw new Error(`Ark response missing data.embedding for input ${index}`)
      }
      totalTokens += Number(arkJson?.usage?.total_tokens || 0)
      embeddings.push({
        object: 'embedding',
        index,
        embedding
      })
    }

    sendJson(res, 200, {
      object: 'list',
      model,
      data: embeddings,
      usage: {
        prompt_tokens: totalTokens,
        total_tokens: totalTokens
      }
    })
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    sendJson(res, 500, { error: { message } })
  }
})

server.listen(port, '127.0.0.1', () => {
  console.log(`Ark multimodal embedding proxy listening on http://127.0.0.1:${port}/v1`)
})

async function requestArkEmbedding({ model, text }) {
  const response = await fetch(`${arkBaseUrl}/embeddings/multimodal`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model,
      input: [{ type: 'text', text }]
    })
  })
  const raw = await response.text()
  let json
  try {
    json = JSON.parse(raw)
  } catch {
    throw new Error(`Ark embeddings returned non-JSON response: ${raw.slice(0, 200)}`)
  }
  if (!response.ok) {
    throw new Error(json?.error?.message || `Ark embeddings failed: ${response.status}`)
  }
  return json
}

function normalizeInputs(input) {
  if (typeof input === 'string') return [input]
  if (Array.isArray(input)) {
    return input.map((item) => (typeof item === 'string' ? item : String(item ?? '')))
  }
  return []
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let body = ''
    req.setEncoding('utf8')
    req.on('data', (chunk) => {
      body += chunk
    })
    req.on('end', () => resolve(body || '{}'))
    req.on('error', reject)
  })
}

function sendJson(res, status, payload) {
  res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' })
  res.end(`${JSON.stringify(payload)}\n`)
}

function trimTrailingSlash(value) {
  return String(value || '').replace(/\/+$/, '')
}

function readSightFlowApiKey() {
  try {
    const settings = JSON.parse(fs.readFileSync(SIGHTFLOW_SETTINGS, 'utf8'))
    return (
      settings?.chatProvider?.config?.embeddingApiKey ||
      settings?.chatProvider?.config?.visionApiKey ||
      settings?.vision?.apiKey ||
      ''
    )
  } catch {
    return ''
  }
}

function readSightFlowEmbeddingModel() {
  try {
    const settings = JSON.parse(fs.readFileSync(SIGHTFLOW_SETTINGS, 'utf8'))
    return settings?.chatProvider?.config?.embeddingModel || ''
  } catch {
    return ''
  }
}

function normalizeEmbeddingModel(model) {
  const value = String(model || '').trim()
  if (!value || value === 'doubao-embedding-vision') return DEFAULT_MODEL
  return value
}
