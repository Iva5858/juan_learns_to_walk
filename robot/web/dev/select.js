// A <select> that is not redrawn while it has focus. The console redraws ~12 times a second; rewriting an open native
// menu (its value, options or disabled state) left it stuck open in the browser: no choice possible, no way out but Cmd-R.
import {Component, html} from '../vendor/preact-htm.module.js';

export class Select extends Component {
  shouldComponentUpdate() { return !(this.base && document.activeElement === this.base); }
  render({children, ...props}) { return html`<select ...${props}>${children}</select>`; }
}
