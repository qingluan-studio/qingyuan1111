const express = require('express');
const cors = require('cors');
const app = express();
app.use(cors());
app.use(express.json());

app.get('/api/ping', (req, res) => res.json({ ok: true }));

app.post('/api/agent', (req, res) => {
  const { command } = req.body || {};
  // 模拟 agent 流程输出
  const response = {
    analysis: `分析员对指令 "${command}" 的思路：\n1) 拆解任务，2) 分派到代码员，3) 检查并打包。`,
    coders: [
      { name: 'coder-1', code: '// coder-1 示例代码\nconsole.log("hello from coder1");' },
      { name: 'coder-2', code: '// coder-2 示例代码\nconsole.log("hello from coder2");' },
      { name: 'coder-3', code: '// coder-3 示例代码\nconsole.log("hello from coder3");' }
    ],
    checkers: [
      { name: 'checker-1', ok: true, notes: '语法检查通过' },
      { name: 'checker-2', ok: true, notes: '功能与需求基本一致' }
    ],
    packer: { exportMd: '# 导出示例\n\n这是打包后的 Markdown 内容，包含生成的代码与说明。' }
  };
  res.json(response);
});

const port = process.env.PORT || 5173;
app.listen(port, () => console.log(`Server running on ${port}`));
