import { defineConfig } from "vite";

export default defineConfig({
  base: "/arca-sport/",
  build: {
    target: "es2022",
    sourcemap: false,
    assetsInlineLimit: 4096
  }
});
