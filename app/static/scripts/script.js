// app/static/scripts/script.js

const chat = document.getElementById("chat")
const promptInput = document.getElementById("prompt-input")
const imageInput = document.getElementById("image-input")
const preview = document.getElementById("image-preview")
const previewImg = document.getElementById("preview-img")
const removeBtn = document.getElementById("remove-image")
const sendBtn = document.getElementById("send-btn")
const adapterSel = document.getElementById("adapter-select")

let selectedFile = null
let previewUrl = null

const STATUSES = [
    "Загрузка адаптера...",
    "Обработка изображения...",
    "Генерация описания...",
]

promptInput.addEventListener("input", () => {
    promptInput.style.height = "auto"
    promptInput.style.height = promptInput.scrollHeight + "px"
})

imageInput.addEventListener("change", (e) => {
    const file = e.target.files[0]
    if (!file) return
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    selectedFile = file
    previewUrl = URL.createObjectURL(file)
    previewImg.src = previewUrl
    preview.hidden = false
})

removeBtn.addEventListener("click", resetImage)

promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault()
        send()
    }
})

sendBtn.addEventListener("click", send)

function resetImage() {
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    selectedFile = null
    previewUrl = null
    imageInput.value = ""
    previewImg.src = ""
    preview.hidden = true
}

function scrollToBottom() {
    chat.scrollTop = chat.scrollHeight
}

function addUserMessage(text, imageUrl) {
    chat.querySelector(".welcome")?.remove()

    const msg = document.createElement("div")
    msg.className = "message"

    const userDiv = document.createElement("div")
    userDiv.className = "message-user"

    if (imageUrl) {
        const img = document.createElement("img")
        img.className = "msg-image"
        img.src = imageUrl
        userDiv.appendChild(img)
    }

    if (text) {
        const bubble = document.createElement("div")
        bubble.className = "bubble"
        bubble.textContent = text
        userDiv.appendChild(bubble)
    }

    msg.appendChild(userDiv)
    chat.appendChild(msg)
    scrollToBottom()
    return msg
}

function addThinking(msg) {
    const hr = document.createElement("hr")
    hr.className = "divider"
    msg.appendChild(hr)

    const container = document.createElement("div")
    container.className = "thinking-container"

    const dots = document.createElement("div")
    dots.className = "thinking"
    dots.innerHTML = "<span></span><span></span><span></span>"

    const status = document.createElement("div")
    status.className = "thinking-status"
    status.textContent = STATUSES[0]

    container.appendChild(dots)
    container.appendChild(status)
    msg.appendChild(container)
    scrollToBottom()

    let i = 0
    const interval = setInterval(() => {
        i = (i + 1) % STATUSES.length
        status.textContent = STATUSES[i]
    }, 1500)

    return {container, interval}
}

function replaceThinkingWithAnswer(msg, thinking, data) {
    clearInterval(thinking.interval)
    thinking.container.remove()

    const modelDiv = document.createElement("div")
    modelDiv.className = "message-model"

    const tag = document.createElement("div")
    tag.className = "adapter-tag"
    tag.textContent = `адаптер: ${data.adapter}`

    const content = document.createElement("div")
    content.className = "model-text"
    content.textContent = data.description || `Ошибка: ${data.error}`

    modelDiv.appendChild(tag)
    modelDiv.appendChild(content)

    if (data.elapsed_s !== undefined) {
        const metrics = document.createElement("div")
        metrics.className = "metrics"
        metrics.innerHTML = `
            <span>${data.elapsed_s}с</span>
            <span>${data.generation_tokens} токенов</span>
            <span>${data.generation_tps} tok/s</span>
            <span>${data.peak_memory_gb} ГБ RAM</span>
        `
        modelDiv.appendChild(metrics)
    }

    msg.appendChild(modelDiv)
    scrollToBottom()
}

async function send() {
    const text = promptInput.value.trim()
    if (!selectedFile && !text) return

    const imageUrl = previewUrl
    const adapterKey = adapterSel.value
    const file = selectedFile

    const msg = addUserMessage(text, imageUrl)
    const thinking = addThinking(msg)

    promptInput.value = ""
    promptInput.style.height = "auto"
    sendBtn.disabled = true

    const formData = new FormData()
    if (file) formData.append("image", file)
    formData.append("prompt", text)
    formData.append("adapter_key", adapterKey)

    resetImage()

    try {
        const response = await fetch("/generate", {method: "POST", body: formData})
        const data = await response.json()
        replaceThinkingWithAnswer(msg, thinking, data)
    } catch (err) {
        replaceThinkingWithAnswer(msg, thinking, {error: err.message, adapter: adapterKey})
    } finally {
        sendBtn.disabled = false
    }
}
