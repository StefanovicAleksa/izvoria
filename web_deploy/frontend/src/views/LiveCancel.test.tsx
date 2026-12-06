// Cancel for the live runs (chat, search, outline): the button and Esc stop the user's own run, and a cancelled run
// puts the question back to edit instead of showing an error.
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { ChatView } from "./ChatView";
import { ReportView } from "./ReportView";
import { SearchView } from "./SearchView";
import { SessionContext } from "../session";
import { fakeGateway, type Call } from "../test-utils";

class FakeEventSource {
  static last: FakeEventSource | null = null;
  static CLOSED = 2;
  readyState = 1;
  listeners: Record<string, ((e: any) => void)[]> = {};
  constructor(public url: string) {
    FakeEventSource.last = this;
  }
  addEventListener(type: string, fn: (e: any) => void) {
    (this.listeners[type] ??= []).push(fn);
  }
  emit(type: string, data?: unknown) {
    this.listeners[type]?.forEach((fn) => fn({ data: data === undefined ? undefined : JSON.stringify(data) }));
  }
  close() {}
}

const session = { me: { console: "firm", firm: null, user: null, languages: ["en", "sr"] }, answerLanguage: "en",
                  setAnswerLanguage: () => {}, signOut: () => {} } as any;

function show(path: string, element: JSX.Element, pattern: string) {
  render(
    <SessionContext.Provider value={session}>
      <MemoryRouter initialEntries={[path]}>
        <Routes><Route path={pattern} element={element} /></Routes>
      </MemoryRouter>
    </SessionContext.Provider>,
  );
}

function gateway(startPath: string): Call[] {
  return fakeGateway({
    "GET /api/conversations": { body: { conversations: [] } },
    "GET /api/searches": { body: { searches: [] } },
    "GET /api/reports": { body: { reports: [] } },
    "GET /api/runs": { body: { runs: [] } },
    [`POST ${startPath}`]: { status: 202, body: { run_id: "run-1", events: "/api/runs/run-1/events" } },
    "POST /api/runs/run-1/cancel": { body: { cancelling: true } },
  });
}

const cancelPosts = (calls: Call[]) => calls.filter((c) => c.method === "POST" && c.url === "/api/runs/run-1/cancel");

async function runStarted() {
  await waitFor(() => expect(FakeEventSource.last).not.toBeNull());
  return FakeEventSource.last!;
}

beforeEach(() => {
  FakeEventSource.last = null;
  (globalThis as any).EventSource = FakeEventSource;
});

describe("cancelling a chat question", () => {
  it("stops the run and puts the question back in the box, out of the conversation", async () => {
    const calls = gateway("/api/chat");
    show("/chat", <ChatView />, "/chat");
    const box = screen.getByPlaceholderText("Ask a question about your material…") as HTMLTextAreaElement;
    fireEvent.change(box, { target: { value: "mistyped question" } });
    fireEvent.click(screen.getByText("Ask"));
    const source = await runStarted();
    expect(screen.getByText("mistyped question")).toBeTruthy();

    fireEvent.click(screen.getByText("Cancel"));
    await waitFor(() => expect(cancelPosts(calls)).toHaveLength(1));
    expect(screen.getByText("Cancelling… the step in progress finishes first.")).toBeTruthy();
    act(() => source.emit("error", { kind: "cancelled", message: "Chat was cancelled." }));

    await waitFor(() => expect(box.value).toBe("mistyped question"));
    expect(screen.queryByText("Cancel")).toBeNull();
    expect(screen.queryByText("Chat was cancelled.")).toBeNull();   // not shown as a failure
    // Back in the box, and no longer in the conversation
    expect(screen.queryByText("mistyped question", { selector: ":not(textarea)" })).toBeNull();
  });

  it("Esc cancels too", async () => {
    const calls = gateway("/api/chat");
    show("/chat", <ChatView />, "/chat");
    fireEvent.change(screen.getByPlaceholderText("Ask a question about your material…"), { target: { value: "q" } });
    fireEvent.click(screen.getByText("Ask"));
    await runStarted();

    fireEvent.keyDown(window, { key: "Escape" });

    await waitFor(() => expect(cancelPosts(calls)).toHaveLength(1));
  });

  it("a real failure is still shown as one", async () => {
    gateway("/api/chat");
    show("/chat", <ChatView />, "/chat");
    fireEvent.change(screen.getByPlaceholderText("Ask a question about your material…"), { target: { value: "q" } });
    fireEvent.click(screen.getByText("Ask"));
    const source = await runStarted();

    act(() => source.emit("error", { kind: "error", message: "The model crashed." }));

    expect(await screen.findByText("The model crashed.")).toBeTruthy();
  });
});

describe("cancelling a search", () => {
  it("stops the run and says it was cancelled, keeping the query", async () => {
    const calls = gateway("/api/search");
    show("/search", <SearchView />, "/search");
    const box = screen.getByPlaceholderText("Search your material…") as HTMLInputElement;
    fireEvent.change(box, { target: { value: "mistyped" } });
    fireEvent.click(screen.getAllByText("Search").find((el) => el.tagName === "BUTTON")!);
    const source = await runStarted();

    fireEvent.click(screen.getByText("Cancel"));
    await waitFor(() => expect(cancelPosts(calls)).toHaveLength(1));
    act(() => source.emit("error", { kind: "cancelled", message: "Search was cancelled." }));

    expect(await screen.findByText("Search cancelled.")).toBeTruthy();
    expect(box.value).toBe("mistyped");
    expect(document.querySelector(".banner.danger")).toBeNull();
  });
});

describe("cancelling an outline", () => {
  it("goes back to the topic, kept as typed, with a note", async () => {
    const calls = gateway("/api/reports/plan");
    show("/reports", <ReportView />, "/reports");
    fireEvent.change(screen.getByPlaceholderText("What should the report cover?"), { target: { value: "a long topic" } });
    fireEvent.click(screen.getByText("Propose an outline"));
    const source = await runStarted();

    fireEvent.click(screen.getByText("Cancel"));
    await waitFor(() => expect(cancelPosts(calls)).toHaveLength(1));
    act(() => source.emit("error", { kind: "cancelled", message: "Proposing a research plan was cancelled." }));

    expect(await screen.findByText("Outline cancelled. Edit the topic and plan again.")).toBeTruthy();
    expect((screen.getByPlaceholderText("What should the report cover?") as HTMLTextAreaElement).value).toBe("a long topic");
  });
});

describe("a Cancel pressed before the run has an id", () => {
  it("is sent as soon as the API returns the id", async () => {
    let accept!: () => void;
    const accepted = new Promise<void>((resolve) => (accept = resolve));
    const calls: Call[] = [];
    gateway("/api/chat");
    const inner = globalThis.fetch;
    globalThis.fetch = vi.fn(async (url: any, init?: any) => {
      if (String(url) === "/api/chat") await accepted;   // the API has not answered yet
      calls.push({ method: init?.method ?? "GET", url: String(url), body: null });
      return (inner as any)(url, init);
    }) as any;
    show("/chat", <ChatView />, "/chat");
    fireEvent.change(screen.getByPlaceholderText("Ask a question about your material…"), { target: { value: "q" } });
    fireEvent.click(screen.getByText("Ask"));

    fireEvent.click(screen.getByText("Cancel"));
    expect(cancelPosts(calls)).toHaveLength(0);
    accept();

    await waitFor(() => expect(cancelPosts(calls)).toHaveLength(1));
  });
});
