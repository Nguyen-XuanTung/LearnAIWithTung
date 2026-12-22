import { createContext, useContext } from 'react';

/**
 * Pixel sizes of the lesson's images (from the generated payload). Setting width and height on <img>
 * lets the browser reserve the space before the file arrives, so the text does not jump while reading.
 */
export const ImageSizeContext = createContext<Record<string, [number, number]>>({});

export function useImageSize(src: string | undefined): { width?: number; height?: number } {
  const sizes = useContext(ImageSizeContext);
  const wh = src ? sizes[src] : undefined;
  return wh ? { width: wh[0], height: wh[1] } : {};
}
