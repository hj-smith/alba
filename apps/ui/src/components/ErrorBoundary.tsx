import React from "react";

interface ErrorBoundaryProps {
  children: React.ReactNode;
  title?: string;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
  componentStack: string;
  copied: boolean;
}

/**
 * 暗房风格顶层 React ErrorBoundary：
 * 隔离任意子面板或弹窗异常，杜绝整窗白屏，并提供一键重载与脱敏错误复制。
 */
export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
      componentStack: "",
      copied: false,
    };
  }

  static getDerivedStateFromError(error: Error): Partial<ErrorBoundaryState> {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    this.setState({
      error,
      componentStack: info.componentStack ?? "",
    });
    console.error("[Alba ErrorBoundary] 捕获到渲染异常:", error, info);
  }

  handleReloadWorkspace = () => {
    this.setState({ hasError: false, error: null, componentStack: "", copied: false });
  };

  handleHardReload = () => {
    if (typeof window !== "undefined") {
      window.location.reload();
    }
  };

  handleCopyDetails = async () => {
    const details = [
      `Alba UI Error Report (${new Date().toISOString()})`,
      `Message: ${this.state.error?.message ?? "Unknown error"}`,
      this.state.error?.stack ? `\nStack:\n${this.state.error.stack}` : "",
      this.state.componentStack ? `\nComponent Stack:${this.state.componentStack}` : "",
    ]
      .filter(Boolean)
      .join("\n");
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(details);
        this.setState({ copied: true });
        window.setTimeout(() => this.setState({ copied: false }), 2000);
      }
    } catch {
      // 剪贴板不可用时静默忽略
    }
  };

  render(): React.ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const message = this.state.error?.message || "发生未知界面异常";
    const stackPreview = (this.state.error?.stack || this.state.componentStack || "").trim();

    return (
      <div
        data-testid="alba-error-boundary"
        style={{
          minHeight: "100vh",
          width: "100vw",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          padding: 24,
          background: "#18181a",
          color: "#ececef",
          fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        }}
      >
        <div
          style={{
            width: "100%",
            maxWidth: 560,
            borderRadius: 16,
            border: "1px solid rgba(226, 180, 120, 0.35)",
            background: "#202024",
            padding: 24,
            boxShadow: "0 20px 60px rgba(0, 0, 0, 0.55)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12 }}>
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: "50%",
                background: "#e05a4f",
                boxShadow: "0 0 12px rgba(224,90,79,0.7)",
              }}
            />
            <h2 style={{ margin: 0, fontSize: 16, fontWeight: 600 }}>
              {this.props.title ?? "Alba 晨曦遇到界面异常（原片与自动暂存已受保护）"}
            </h2>
          </div>

          <p style={{ margin: "0 0 12px", fontSize: 12, color: "#b5b5be", lineHeight: 1.6 }}>
            已自动隔离异常，防止整个窗口空白。你可以先尝试恢复工作台，或复制报错信息用于反馈排查。
          </p>

          <div
            style={{
              borderRadius: 10,
              border: "1px solid rgba(255,255,255,0.1)",
              background: "#141416",
              padding: "10px 12px",
              marginBottom: 16,
              fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
              fontSize: 11,
              color: "#f29b92",
              maxHeight: 180,
              overflow: "auto",
              whiteSpace: "pre-wrap",
              wordBreak: "break-word",
            }}
          >
            {message}
            {stackPreview ? `\n\n${stackPreview.slice(0, 900)}` : ""}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: 10, justifyContent: "flex-end" }}>
            <button
              type="button"
              onClick={this.handleCopyDetails}
              style={{
                padding: "7px 14px",
                borderRadius: 8,
                border: "1px solid rgba(255,255,255,0.18)",
                background: "#2a2a30",
                color: "#ececef",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              {this.state.copied ? "已复制错误详情" : "复制错误详情"}
            </button>
            <button
              type="button"
              onClick={this.handleHardReload}
              style={{
                padding: "7px 14px",
                borderRadius: 8,
                border: "1px solid rgba(226, 180, 120, 0.45)",
                background: "rgba(226, 180, 120, 0.14)",
                color: "#e2b478",
                fontSize: 12,
                cursor: "pointer",
              }}
            >
              重新加载窗口
            </button>
            <button
              type="button"
              data-testid="error-boundary-reload-btn"
              onClick={this.handleReloadWorkspace}
              style={{
                padding: "7px 16px",
                borderRadius: 8,
                border: "none",
                background: "#e2b478",
                color: "#18181a",
                fontSize: 12,
                fontWeight: 600,
                cursor: "pointer",
              }}
            >
              恢复工作台
            </button>
          </div>
        </div>
      </div>
    );
  }
}
