import { ButtonHTMLAttributes, ReactNode } from "react";

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  children: ReactNode;
  tone?: "primary" | "neutral" | "danger" | "ghost";
};

export function Button({ tone = "primary", children, ...props }: ButtonProps): JSX.Element {
  const toneClass =
    tone === "danger"
      ? "button danger"
      : tone === "neutral"
        ? "button neutral"
        : tone === "ghost"
          ? "button ghost"
          : "button primary";
  const className = [toneClass, props.className].filter(Boolean).join(" ");

  return (
    <button {...props} className={className}>
      {children}
    </button>
  );
}
