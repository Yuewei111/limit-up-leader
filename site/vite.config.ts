import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base 用相对路径:GitHub Pages 的地址是 https://用户名.github.io/仓库名/,用相对路径就不用关心仓库叫什么
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  build: { outDir: "dist", chunkSizeWarningLimit: 900 },
});
