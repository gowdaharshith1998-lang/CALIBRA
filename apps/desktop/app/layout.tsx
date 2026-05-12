import "./globals.css";
import type { ReactNode } from "react";

export const metadata = {
  title: "Calibra Desktop",
  description: "Calibra local runtime dashboard",
};

export default function RootLayout({ children }: { children: ReactNode }): JSX.Element {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
