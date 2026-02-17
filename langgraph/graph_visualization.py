from __future__ import annotations

from pathlib import Path

from src.langgraph.workflow import get_compare_app

print(">>> visualize_graph.py started")
def main():
    app = get_compare_app()

    out_dir = Path(__file__).resolve().parents[2] / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Mermaid（テキスト）を保存：確実にできる
    mermaid_path = out_dir / "langgraph_flow.mmd"

    # LangGraphのバージョンによって呼び方が少し違うので両対応
    graph_obj = app.get_graph()
    mermaid = None

    if hasattr(graph_obj, "draw_mermaid"):
        mermaid = graph_obj.draw_mermaid()
    elif hasattr(graph_obj, "to_mermaid"):
        mermaid = graph_obj.to_mermaid()
    else:
        raise RuntimeError("Mermaid export method not found on this LangGraph version.")

    mermaid_path.write_text(mermaid, encoding="utf-8")
    print("Saved Mermaid:", mermaid_path)

    # 2) PNGを書き出し（環境によっては成功する）
    png_path = out_dir / "langgraph_flow.png"
    if hasattr(graph_obj, "draw_mermaid_png"):
        png_bytes = graph_obj.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        print("Saved PNG:", png_path)
    else:
        print("PNG export not supported in this LangGraph version. Use the .mmd file instead.")


if __name__ == "__main__":
    main()
    
print(">>> visualize_graph.py finished")