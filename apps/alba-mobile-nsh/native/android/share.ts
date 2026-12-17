import { Application } from "nsh/desktop";

// AppActivity / ShareReceiver copies SEND and SEND_MULTIPLE content URIs
// into the app's private cache. Consume only the paths from this event.
export function listen(receive: (files: string[]) => void) {
  return Application.on("openFiles", ({ paths }) => receive(paths));
}
