(() => {
  "use strict";

  const messagesEl = document.getElementById("messages");
  const form = document.getElementById("composer");
  const input = document.getElementById("message");
  const sendButton = document.getElementById("send");
  const newChatButton = document.getElementById("new-chat");
  const threadChip = document.getElementById("thread-chip");
  const streamState = document.getElementById("stream-state");
  const composer = form;

  const state = {
    conversationId: null,
    streaming: false,
    controller: null,
  };

  const WELCOME =
    "你好，我是 MewShop 售后客服小M。订单号、商品问题和期望的处理方式都可以直接告诉我；如果订单号暂时找不到，也先说说遇到了什么。";

  const QUICK_PROMPTS = [
    {
      label: "耳机收到就坏了",
      text: "你好，我收到的耳机是坏的，想换一个新的。",
    },
    {
      label: "物流一直不更新",
      text: "我的订单物流三天没更新了，能帮我查一下吗？",
    },
    {
      label: "尺码不合适想退货",
      text: "鞋子尺码不合适，我想退货退款，需要怎么处理？",
    },
  ];

  const timeFormatter = new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
  });

  function currentTime() {
    return timeFormatter.format(new Date());
  }

  function updateThreadChip() {
    if (state.conversationId) {
      const id = String(state.conversationId).toUpperCase();
      threadChip.textContent = `THREAD · ${id.slice(-6)}`;
      threadChip.title = id;
      return;
    }
    threadChip.textContent = "NEW THREAD";
    threadChip.title = "当前会话编号";
  }

  function updateSendState() {
    if (state.streaming) {
      sendButton.disabled = false;
      sendButton.setAttribute("aria-label", "停止生成");
      return;
    }
    sendButton.disabled = !input.value.trim();
    sendButton.setAttribute("aria-label", "发送消息");
  }

  function setStreaming(streaming) {
    state.streaming = streaming;
    composer.classList.toggle("is-streaming", streaming);
    messagesEl.setAttribute("aria-busy", String(streaming));
    input.disabled = streaming;
    streamState.textContent = streaming ? "正在接收回复…" : "SSE · 实时连接";
    document.querySelectorAll(".quick-prompt").forEach((button) => {
      button.disabled = streaming;
    });
    updateSendState();
    if (!streaming) {
      input.focus();
    }
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 142)}px`;
  }

  function scrollToBottom(force = false) {
    const distance =
      messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight;
    if (!force && distance > 90) {
      return;
    }
    requestAnimationFrame(() => {
      messagesEl.scrollTop = messagesEl.scrollHeight;
    });
  }

  function appendMessage(role, text, options = {}) {
    const { thinking = false, error = false } = options;

    const article = document.createElement("article");
    article.className = `message message--${role}`;
    if (error) {
      article.classList.add("message--error");
    }
    if (thinking) {
      article.classList.add("is-thinking");
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const label = document.createElement("span");
    label.textContent = error
      ? "SYSTEM · 提示"
      : role === "user"
        ? "YOU"
        : "小M · 售后专席";

    const time = document.createElement("span");
    time.className = "message-time";
    time.textContent = currentTime();

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    const content = document.createElement("div");
    content.className = "message-content";
    if (thinking) {
      content.innerHTML =
        '<span class="thinking-dots" aria-label="正在输入"><i></i><i></i><i></i></span>';
    } else {
      content.textContent = text;
    }

    meta.append(label, time);
    bubble.append(content);
    article.append(meta, bubble);
    messagesEl.append(article);
    scrollToBottom();

    return { article, content, meta, bubble };
  }

  function appendNote(message, text) {
    const note = document.createElement("span");
    note.className = "message-note";
    note.textContent = text;
    message.content.append(note);
    scrollToBottom();
  }

  const TOOL_LABELS = {
    query_order: "订单查询",
    query_product: "商品查询",
    query_logistics: "物流查询",
    query_faq: "FAQ 查询",
    create_ticket: "创建工单",
  };

  function updateToolBadge(assistant, data) {
    let trail = assistant.bubble.querySelector(".tool-trail");
    if (!trail) {
      trail = document.createElement("div");
      trail.className = "tool-trail";
      assistant.bubble.prepend(trail);
    }

    let badge = trail.querySelector(`[data-tool="${data.name}"]`);
    if (!badge) {
      badge = document.createElement("span");
      badge.className = "tool-badge";
      badge.dataset.tool = data.name;
      badge.textContent = data.label || TOOL_LABELS[data.name] || data.name;
      trail.append(badge);
    }

    if (data.status === "running") {
      badge.classList.add("is-running");
      badge.classList.remove("is-ok", "is-error");
    } else if (data.status === "done") {
      badge.classList.remove("is-running");
      badge.classList.add(data.ok ? "is-ok" : "is-error");
    }
    scrollToBottom();
  }

  function renderWelcome() {
    messagesEl.replaceChildren();
    appendMessage("assistant", WELCOME);

    const wrap = document.createElement("div");
    wrap.className = "quick-prompts";

    const label = document.createElement("span");
    label.className = "quick-label";
    label.textContent = "你可以这样开始";

    wrap.append(label);
    QUICK_PROMPTS.forEach((prompt) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "quick-prompt";
      button.textContent = prompt.label;
      button.addEventListener("click", () => {
        if (state.streaming) {
          return;
        }
        sendMessage(prompt.text);
      });
      wrap.append(button);
    });

    messagesEl.append(wrap);
    scrollToBottom(true);
  }

  function parseFrame(frame) {
    let event = "message";
    const dataLines = [];

    for (const rawLine of frame.split(/\r?\n/)) {
      if (rawLine.startsWith("event:")) {
        event = rawLine.slice(6).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice(5).replace(/^\s/, ""));
      }
    }

    if (!dataLines.length) {
      return null;
    }

    const rawData = dataLines.join("\n");
    try {
      return { event, data: JSON.parse(rawData) };
    } catch {
      return { event, data: {} };
    }
  }

  async function consumeSSE(response, onEvent) {
    if (!response.body) {
      throw new Error("浏览器不支持流式响应。");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    const flush = () => {
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        const parsed = parseFrame(frame);
        if (parsed) {
          onEvent(parsed.event, parsed.data);
        }
        boundary = buffer.indexOf("\n\n");
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");
        flush();
      }
      buffer += decoder.decode();
      if (buffer.trim()) {
        const parsed = parseFrame(buffer);
        if (parsed) {
          onEvent(parsed.event, parsed.data);
        }
      }
    } finally {
      reader.releaseLock();
    }
  }

  async function readErrorDetail(response) {
    const fallback = `请求失败（${response.status}）`;
    try {
      const payload = await response.json();
      if (payload && typeof payload.detail === "string" && payload.detail) {
        return payload.detail;
      }
    } catch {
      // Keep the status-based fallback for non-JSON responses.
    }
    return fallback;
  }

  async function sendMessage(rawText) {
    const message = rawText.trim();
    if (!message || state.streaming) {
      return;
    }

    input.value = "";
    resizeInput();
    updateSendState();
    messagesEl.querySelector(".quick-prompts")?.remove();
    appendMessage("user", message);

    const assistant = appendMessage("assistant", "", { thinking: true });
    const controller = new AbortController();
    state.controller = controller;
    setStreaming(true);

    let received = false;
    let done = false;

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          message,
          conversation_id: state.conversationId,
        }),
        signal: controller.signal,
      });

      if (!response.ok) {
        throw new Error(await readErrorDetail(response));
      }

      await consumeSSE(response, (event, data) => {
        if (event === "meta") {
          if (data.conversation_id) {
            state.conversationId = data.conversation_id;
            updateThreadChip();
          }
          return;
        }

        if (event === "tool") {
          updateToolBadge(assistant, data);
          return;
        }

        if (event === "token") {
          if (!received) {
            assistant.article.classList.remove("is-thinking");
            assistant.content.textContent = "";
            assistant.content.classList.add("is-streaming");
            received = true;
          }
          assistant.content.textContent += String(data.delta || "");
          scrollToBottom();
          return;
        }

        if (event === "done") {
          done = true;
          if (data.conversation_id) {
            state.conversationId = data.conversation_id;
            updateThreadChip();
          }
          return;
        }

        if (event === "error") {
          throw new Error(data.message || "生成失败，请稍后重试。");
        }
      });

      if (!done) {
        throw new Error("连接意外结束，请重试。");
      }

      assistant.article.classList.remove("is-thinking");
      assistant.content.classList.remove("is-streaming");

      if (!received) {
        assistant.article.classList.add("message--error");
        assistant.meta.firstElementChild.textContent = "SYSTEM · 提示";
        assistant.content.textContent = "模型没有返回内容，请重试。";
      }
    } catch (error) {
      if (!assistant.article.isConnected) {
        return;
      }

      assistant.article.classList.remove("is-thinking");
      assistant.content.classList.remove("is-streaming");

      if (error.name === "AbortError") {
        if (assistant.content.textContent.trim()) {
          assistant.article.classList.add("message--error");
          assistant.meta.firstElementChild.textContent = "SYSTEM · 已停止";
          appendNote(assistant, "已停止生成");
        } else {
          assistant.article.remove();
        }
      } else {
        controller.abort();
        assistant.article.classList.add("message--error");
        assistant.meta.firstElementChild.textContent = "SYSTEM · 提示";
        if (assistant.content.textContent.trim()) {
          appendNote(assistant, error.message || "连接中断，未收到完整回复。");
        } else {
          assistant.content.textContent = error.message || "连接失败，请稍后重试。";
        }
      }
    } finally {
      state.controller = null;
      setStreaming(false);
      if (input.isConnected) {
        input.focus();
      }
    }
  }

  function startNewChat() {
    if (state.streaming) {
      state.controller?.abort();
    }
    state.conversationId = null;
    updateThreadChip();
    input.value = "";
    resizeInput();
    renderWelcome();
    setStreaming(false);
    input.focus();
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.streaming) {
      state.controller?.abort();
      return;
    }
    sendMessage(input.value);
  });

  input.addEventListener("input", () => {
    resizeInput();
    updateSendState();
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.streaming) {
        form.requestSubmit();
      }
    }
  });

  newChatButton.addEventListener("click", startNewChat);

  renderWelcome();
  updateThreadChip();
  updateSendState();
  input.focus();
})();
