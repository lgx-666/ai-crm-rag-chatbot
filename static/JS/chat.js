// static/JS/chat.js
(function () {
    // 登录状态检查
    const token = localStorage.getItem('token');
    if (!token) { window.location.href = '/'; return; }   // 改成检查 token
    const user = JSON.parse(localStorage.getItem('user') || '{}');
    document.getElementById('userDisplay').textContent = user.phone_number || '未登录';

    // 退出登录
    document.getElementById('logoutBtn').addEventListener('click', () => {
        localStorage.removeItem('token')
        localStorage.removeItem('user');
        localStorage.removeItem('phone_number');
        window.location.href = '/';
    });

    const chatMessages = document.getElementById('chatMessages');
    const userInput = document.getElementById('userInput');
    const sendButton = document.getElementById('sendButton');
    const typingIndicator = document.getElementById('typingIndicator');
    const errorMessage = document.getElementById('errorMessage');
    const strictToggle = document.getElementById('strictToggle');

    // 「只用知识库作答」开关：持久化到 localStorage，随 /chat 请求传 strict
    strictToggle.checked = localStorage.getItem('strict') === '1';
    strictToggle.addEventListener('change', () => {
        localStorage.setItem('strict', strictToggle.checked ? '1' : '0');
    });

    let isWaiting = false;

    // ---------- 安全 markdown 渲染 ----------
    // 先整体转义 HTML（任何注入的 <script>/onerror 都变死文本，杜绝 XSS），
    // 再把 markdown 语法转成安全标签。不引外部库，链接仅放行 http/https/mailto。
    function escapeHtml(s) {
        return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
                .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    function renderMarkdown(text) {
        let s = escapeHtml(String(text == null ? '' : text));
        const blocks = [];
        s = s.replace(/```([\s\S]*?)```/g, function (_, code) {
            blocks.push('<pre><code>' + code.replace(/^\n/, '').replace(/\n$/, '') + '</code></pre>');
            return '\uE000' + (blocks.length - 1) + '\uE001';
        });
        s = s.replace(/`([^`\n]+)`/g, '<code>$1</code>');
        s = s.replace(/^######\s+(.*)$/gm, '<h6>$1</h6>')
             .replace(/^#####\s+(.*)$/gm, '<h5>$1</h5>')
             .replace(/^####\s+(.*)$/gm, '<h4>$1</h4>')
             .replace(/^###\s+(.*)$/gm, '<h3>$1</h3>')
             .replace(/^##\s+(.*)$/gm, '<h2>$1</h2>')
             .replace(/^#\s+(.*)$/gm, '<h1>$1</h1>');
        s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
             .replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
        s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (_, label, url) {
            if (/^(https?:|mailto:)/i.test(url)) {
                return '<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + label + '</a>';
            }
            return label;
        });
        // 表格：连续「| … |」行且第二行为分隔行（|:---|）⇒ 转 <table>。单元格已先转义，安全。
        const tables = [];
        const srcLines = s.split('\n');
        const keptLines = [];
        for (let i = 0; i < srcLines.length; i++) {
            const line = srcLines[i].trim();
            const next = (srcLines[i + 1] || '').trim();
            const isRow = /^\|.*\|/.test(line);
            const isSep = /^\|[\s:\-|]+\|/.test(next) && next.indexOf('-') >= 0;
            if (isRow && isSep) {
                const rows = [line];
                let j = i + 2;
                while (j < srcLines.length && /^\|.*\|/.test(srcLines[j].trim())) {
                    rows.push(srcLines[j].trim()); j++;
                }
                const parse = function (r) {
                    return r.replace(/^\|/, '').replace(/\|$/, '').split('|').map(function (c) { return c.trim(); });
                };
                let html = '<table><thead><tr>' + parse(rows[0]).map(function (c) { return '<th>' + c + '</th>'; }).join('') + '</tr></thead><tbody>';
                for (let k = 1; k < rows.length; k++) {
                    html += '<tr>' + parse(rows[k]).map(function (c) { return '<td>' + c + '</td>'; }).join('') + '</tr>';
                }
                html += '</tbody></table>';
                tables.push(html);
                keptLines.push('\uE002' + (tables.length - 1) + '\uE003');
                i = j - 1;
            } else {
                keptLines.push(srcLines[i]);
            }
        }
        s = keptLines.join('\n');
        const lines = s.split('\n');
        const out = [];
        let listType = null;
        const closeList = function () {
            if (listType) { out.push(listType === 'ul' ? '</ul>' : '</ol>'); listType = null; }
        };
        for (const raw of lines) {
            const line = raw.trim();
            if (!line) { closeList(); continue; }
            if (/^\uE000\d+\uE001$/.test(line) || /^\uE002\d+\uE003$/.test(line) || /^<h[1-6]>/.test(line)) { closeList(); out.push(line); continue; }
            let m = line.match(/^[-*]\s+(.*)$/);
            if (m) {
                if (listType !== 'ul') { closeList(); out.push('<ul>'); listType = 'ul'; }
                out.push('<li>' + m[1] + '</li>'); continue;
            }
            m = line.match(/^\d+\.\s+(.*)$/);
            if (m) {
                if (listType !== 'ol') { closeList(); out.push('<ol>'); listType = 'ol'; }
                out.push('<li>' + m[1] + '</li>'); continue;
            }
            closeList();
            out.push('<p>' + line + '</p>');
        }
        closeList();
        s = out.join('');
        s = s.replace(/\uE000(\d+)\uE001/g, function (_, i) { return blocks[+i]; });
        s = s.replace(/\uE002(\d+)\uE003/g, function (_, i) { return tables[+i]; });
        return s;
    }

    // 创建消息元素（供加载历史和发送消息使用）
    function createMessageElement(role, content) {
        const wrapper = document.createElement('div');
        wrapper.className = `message ${role}`;
        const avatar = document.createElement('div');
        avatar.className = 'avatar';
        avatar.textContent = role === 'user' ? '我' : '码';
        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        if (role === 'assistant') {
            bubble.innerHTML = renderMarkdown(content);   // 助手答案渲染 markdown（已先转义防 XSS）
        } else {
            bubble.textContent = content;                 // 用户输入仍纯文本
        }

        if (role === 'assistant') {
            wrapper.appendChild(avatar);
            wrapper.appendChild(bubble);
        } else {
            wrapper.appendChild(bubble);
            wrapper.appendChild(avatar);
        }
        return wrapper;
    }

    // 添加消息到界面（不保存到数据库，仅显示）
    function addMessage(role, content) {
        const el = createMessageElement(role, content);
        chatMessages.appendChild(el);
        chatMessages.scrollTop = chatMessages.scrollHeight;
        return el;
    }

    // ---------- 加载历史记录 ----------
    async function loadHistory() {
        try {
            const resp = await fetch('/chat_history', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': 'Bearer ' + localStorage.getItem('token')
                }
            });
            const data = await resp.json();
            if (resp.ok && data.history) {
                // 清空聊天区域（清除初始欢迎消息）
                chatMessages.innerHTML = '';
                if (data.history.length === 0) {
                    // 没有历史，显示默认欢迎消息
                    const welcomeDiv = document.createElement('div');
                    welcomeDiv.className = 'message assistant';
                    welcomeDiv.innerHTML = `<div class="avatar">码</div><div class="bubble">您好！我是码问（CodeAsk），可解答编程语言、计算机原理、数据库、框架等计算机技术问题。</div>`;
                    chatMessages.appendChild(welcomeDiv);
                } else {
                    // 逐条渲染历史消息
                    data.history.forEach(msg => {
                        const el = createMessageElement(msg.role, msg.content);
                        chatMessages.appendChild(el);
                    });
                    chatMessages.scrollTop = chatMessages.scrollHeight;
                }
            } else {
                console.warn('加载历史记录失败:', data.error);
            }
        } catch (e) {
            console.warn('加载历史记录网络错误:', e);
        }
    }

    // 显示错误
    function showError(msg) {
        errorMessage.textContent = msg;
        errorMessage.classList.add('show');
        setTimeout(() => errorMessage.classList.remove('show'), 5000);
    }

    // 发送消息
    async function sendMessage() {
        const query = userInput.value.trim();
        if (!query || isWaiting) return;

        userInput.value = '';
        isWaiting = true;
        sendButton.disabled = true;
        typingIndicator.classList.add('active');

        // 添加用户消息（立即显示）
        addMessage('user', query);

        // 创建助手消息占位
        const assistantMsg = createMessageElement('assistant', '');
        chatMessages.appendChild(assistantMsg);
        const bubble = assistantMsg.querySelector('.bubble');
        chatMessages.scrollTop = chatMessages.scrollHeight;

        let fullContent = '';

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Authorization': 'Bearer ' + localStorage.getItem('token')
                },
                body: JSON.stringify({ query: query, strict: strictToggle.checked })
            });

            if (!response.ok) {
                const errText = await response.text();
                throw new Error(`服务器错误 (${response.status}): ${errText}`);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder('utf-8');
            let buffer = '';

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });

                const events = buffer.split('\n\n');   // 按 SSE 事件分隔符切
                buffer = events.pop() || '';           // 最后一段可能没收全，留到下一轮拼

                for (const evt of events) {
                    const line = evt.trim();
                    if (!line.startsWith('data:')) continue;
                    const payload = line.slice(5).trim();       // 去掉 "data:" 前缀
                    if (payload === '[DONE]') continue;         // 结束标志，跳过
                    try {
                        const json = JSON.parse(payload);
                        if (json.content !== undefined) {
                            fullContent += json.content;
                            bubble.innerHTML = renderMarkdown(fullContent);
                            chatMessages.scrollTop = chatMessages.scrollHeight;
                        } else if (json.error) {
                            showError(json.error);
                        }
                    } catch (e) {
                        console.warn('解析SSE失败:', payload, e);
                    }
                }
            }
        } catch (error) {
            console.error('请求失败:', error);
            showError('网络错误或服务器异常，请稍后重试。');
            if (assistantMsg.parentNode) {
                assistantMsg.remove();
            }
        } finally {
            isWaiting = false;
            sendButton.disabled = false;
            typingIndicator.classList.remove('active');
            if (fullContent === '' && assistantMsg.parentNode) {
                assistantMsg.remove();
            }
        }
    }

    // 事件绑定
    sendButton.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            e.preventDefault();
            sendMessage();
        }
    });

    // ---------- 初始化：加载历史记录 ----------
    loadHistory();

    userInput.focus();
})();