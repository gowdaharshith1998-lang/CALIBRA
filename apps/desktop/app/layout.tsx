import "./globals.css";
import type { ReactNode } from "react";
import { RuntimeStatusProvider } from "@/components/runtime/RuntimeStatusContext";

export const metadata = {
  title: "Calibra Desktop",
  description: "Calibra local runtime dashboard",
};

export default function RootLayout({ children }: { children: ReactNode }): JSX.Element {
  return (
    <html lang="en">
      <body>
        <RuntimeStatusProvider>{children}</RuntimeStatusProvider>
      </body>
    </html>
  );
}
