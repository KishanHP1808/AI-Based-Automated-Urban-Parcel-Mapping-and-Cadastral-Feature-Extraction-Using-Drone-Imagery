/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        olive: {
          950: "#121F1A",
          900: "#1B2E27",
          800: "#263F36",
          700: "#314F44",
          600: "#3E6254",
          500: "#537A6C",
          400: "#759A8C",
        },
        beige: {
          50: "#FAF7F1",
          100: "#F3EFE6",
          200: "#E9E2D3",
          300: "#D5CCB9",
          400: "#B8AF9C",
          500: "#948C7B",
        },
        electric: {
          300: "#C49BFF",
          400: "#A46CF9",
          500: "#8B45F7",
          600: "#742EE3",
          700: "#5C1EC2",
        },
        slate: {
          50: "#FAF7F1",
          100: "#F3EFE6",
          200: "#E9E2D3",
          300: "#D5CCB9",
          400: "#B5AC9B",
          500: "#8B877B",
          600: "#4D685E",
          700: "#365348",
          800: "#263F36",
          900: "#1C3029",
          950: "#13211C",
        },
        gis: {
          bg: "#1B2E27",
          panel: "#263F36",
          card: "#E9E2D3",
          border: "#365348",
          accent: "#8B45F7",
        },
      },
      fontFamily: {
        sans: ['"Inter"', '"Segoe UI"', "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', '"Fira Code"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};
