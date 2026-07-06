# Qingyuan Agent - MVP

这是一个多代理（分析员、代码员、检查员、扩展员、打包员）交互平台的最小可运行骨架（MVP）。

目的：先搭建前端 UI 与后端模拟 agent 流程，方便你在线测试界面与工作流；后续再接入真实 LLM、向量数据库与更多功能。

重要：不要在代码中放置任何真实 API Key。在部署前，请将密钥添加到仓库 Secrets 或环境变量（参考 .env.example）。

快速开始（在服务器或云主机上运行）：
1. 进入 backend，安装依赖并启动：
   cd backend
   npm install
   npm start

2. 进入 frontend，安装依赖并启动开发服务器（需要 Node.js 环境）：
   cd frontend
   npm install
   npm run dev

说明：当前后端为演示用的模拟 agent 服务，返回固定示例输出；后续我会在代码里标注替换为真实 LLM 提供者的位置。
