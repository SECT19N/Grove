# Accessibility

We want Grove to be usable by as many people as possible. It is a code library, so this page covers what it shows: HTML reports, SVG charts and console output. We do not claim conformance with a standard such as WCAG.

## What works today

- Reports follow the light or dark setting of the system.
- Charts carry their title as a text label, and the order of the series colors is chosen to keep neighbours apart for color-blind readers.
- In reports, charts with numbers also offer them as a table, under "Numbers".
- Line charts can be focused with the keyboard and read with the left and right arrow keys.
- Training results can be written as plain CSV with `CsvLog`.

## Supported environments

Reports are single HTML files for current desktop browsers with JavaScript. Without it, the charts and tables still show, but not the values under the pointer. There is no list of tested screen readers yet.

## Known limitations

- Values shown while moving along a chart are not announced to screen readers. Use the table.
- Outside line charts, values under the pointer cannot be reached with the keyboard. Use the table where there is one.
- Image grids and other pictures have only their title as a description, and no table.
- A report reloads every few seconds during training, which can interrupt reading. A copy of the file reloads too, so it is best read after the training ends.
- `ProgressBar` redraws its line, which can be noisy with a screen reader. Leave it out of `Callbacks` and use `CsvLog` instead.

## Reporting a barrier

[Open an accessibility issue](https://github.com/SECT19N/Grove/issues/new?template=accessibility.yml). Tell us what you tried to do, what got in the way, and which browser and assistive technology you use. You do not need to share anything about your health.
