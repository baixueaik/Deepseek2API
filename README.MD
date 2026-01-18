# DeepSeek2API

DeepSeek API 转换服务，提供 OpenAI 和 Claude 兼容的接口。

## 功能

- 🔄 API 协议转换（OpenAI/Claude 兼容）
- 👥 多账号池轮换管理
- 🔐 自动 PoW 验证
- 🐳 Docker/Vercel 部署支持

## 支持的模型

- `deepseek-chat`
- `deepseek-reasoner`（思维链）
- `deepseek-chat-search`（联网搜索）
- `deepseek-reasoner-search`（思维链+搜索）

## 快速开始

### 配置

复制 `example.config.json` 为 `config.json` 并填入你的账号信息：

```bash
cp example.config.json config.json
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动服务

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 5001
```

### Docker 部署

```bash
docker-compose up -d
```

## API 端点

| 端点 | 说明 |
|------|------|
| `/v1/chat/completions` | OpenAI 兼容接口 |
| `/anthropic/v1/messages` | Claude 兼容接口 |
| `/v1/models` | 模型列表 |
| `/pool/status` | 账号池状态 |

## License

GPL-3.0
