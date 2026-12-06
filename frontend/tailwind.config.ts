import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#0B2545", muted: "#5B6B82", paper: "#F5F7FA", line: "#DCE3EC",
        accent: { DEFAULT: "#2F6FDE", soft: "#E8F0FD" },
        safe: { DEFAULT: "#0F9D8A", soft: "#E3F5F2" },
        warn: { DEFAULT: "#C9820F", soft: "#FDF3DF" },
        alert: { DEFAULT: "#D64545", soft: "#FCEBEB" },
      },
      fontFamily: {
        sans: ['"Avenir Next"', '"Segoe UI"', "system-ui", "-apple-system", "sans-serif"],
        serif: ['"Iowan Old Style"', "Charter", '"Palatino Linotype"', "Georgia", "serif"],
      },
    },
  },
  plugins: [],
};
export default config;
