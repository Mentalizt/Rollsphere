import express from 'express';
import http from 'node:http';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';
import { MultiplayerCoordinator } from './src/server/multiplayerRoom.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

async function startServer(): Promise<void> {
  const app = express();
  const httpServer = http.createServer(app);
  const port = Number(process.env.PORT) || 3000;

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.get('/rollsphere-itch.zip', (_req, res) => {
    const zipPath = path.resolve(__dirname, 'rollsphere-itch.zip');
    if (!fs.existsSync(zipPath)) {
      res.status(404).send('Zip not found');
      return;
    }
    res.download(zipPath, 'rollsphere-itch.zip');
  });

  const coordinator = new MultiplayerCoordinator(true);
  const wss = new WebSocketServer({ server: httpServer, path: '/ws' });
  const aliveSockets = new WeakSet<object>();

  wss.on('connection', (ws) => {
    aliveSockets.add(ws);
    const client = coordinator.registerClient(ws);

    ws.on('pong', () => {
      aliveSockets.add(ws);
    });

    ws.on('message', (data) => {
      coordinator.handleMessage(client.id, data.toString());
    });

    ws.on('close', () => {
      coordinator.handleDisconnect(client.id);
    });

    ws.on('error', () => {
      coordinator.handleDisconnect(client.id);
    });
  });

  const heartbeat = setInterval(() => {
    for (const ws of wss.clients) {
      if (!aliveSockets.has(ws)) {
        ws.terminate();
        continue;
      }
      aliveSockets.delete(ws);
      if (ws.readyState === 1) {
        ws.ping();
      }
    }
  }, 20000);
  wss.on('close', () => clearInterval(heartbeat));

  const isProd = process.env.NODE_ENV === 'production';
  const distDir = path.resolve(__dirname, 'dist');

  if (!isProd || !fs.existsSync(distDir)) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(port, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
