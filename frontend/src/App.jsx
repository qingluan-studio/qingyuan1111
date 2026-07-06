import React, { useState } from 'react';

export default function App() {
  const [cmd, setCmd] = useState('');
  const [res, setRes] = useState(null);

  const send = async () => {
    try {
      const r = await fetch('/api/agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command: cmd })
      });
      const j = await r.json();
      setRes(j);
    } catch (e) {
      setRes({ error: String(e) });
    }
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <h3>Agents</h3>
        <ul>
          <li>分析员</li>
          <li>代码员 x3</li>
          <li>检查员 x2</li>
          <li>扩展员</li>
          <li>打包员</li>
        </ul>
      </aside>
      <main className="main">
        <h1>Qingyuan Agent MVP</h1>
        <textarea value={cmd} onChange={e => setCmd(e.target.value)} placeholder="在这里下达命令" />
        <button onClick={send}>下达命令</button>

        <div className="output">
          {res && (
            <>
              <h2>分析员思路</h2>
              <pre>{res.analysis}</pre>

              <h2>代码员代码</h2>
              {res.coders.map(c => (
                <div key={c.name}>
                  <h3>{c.name}</h3>
                  <pre>{c.code}</pre>
                </div>
              ))}

              <h2>检查员</h2>
              {res.checkers.map(c => (
                <div key={c.name}>
                  <h3>{c.name}</h3>
                  <pre>{JSON.stringify(c, null, 2)}</pre>
                </div>
              ))}

              <h2>打包员导出</h2>
              <pre>{res.packer.exportMd}</pre>
            </>
          )}
        </div>
      </main>
    </div>
  );
}
