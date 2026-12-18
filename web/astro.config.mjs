import { defineConfig } from "astro/config";

export default defineConfig({
  site: "https://decision-chess.suvijakv.dev",
  output: "static",
  build: {
    format: "directory",
  },
});
