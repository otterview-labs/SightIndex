/** Only local passive image files have a preview representation. */
export function previewUrl(url: string | null | undefined, size: 320 | 640): string {
  if (!url) return "";
  const [path, fragment] = url.split("#", 2);
  if (!/^\/data\/[^?]+\.(?:jpe?g|png|webp|bmp|gif)(?:\?|$)/i.test(path)) return url;
  const preview = `${path}${path.includes("?") ? "&" : "?"}preview=${size}`;
  return fragment ? `${preview}#${fragment}` : preview;
}
