import path from "node:path"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

// The build is served by Django: index.html through console.views.app and the
// assets through WhiteNoise under /static/console/app/. In dev, Vite proxies
// the API, the classic admin and media routes to the Django dev server.
const DJANGO = process.env.DJANGO_URL ?? "http://localhost:9111"

export default defineConfig(({ command }) => ({
  base: command === "build" ? "/static/console/app/" : "/app/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(__dirname, "src") } },
  build: {
    outDir: path.resolve(__dirname, "../console/static/console/app"),
    emptyOutDir: true,
    chunkSizeWarningLimit: 900,
  },
  server: {
    port: 5180,
    host: true,
    proxy: {
      "/api": DJANGO,
      "/admin": DJANGO,
      "/static": DJANGO,
      "/django-rq": DJANGO,
    },
  },
}))
