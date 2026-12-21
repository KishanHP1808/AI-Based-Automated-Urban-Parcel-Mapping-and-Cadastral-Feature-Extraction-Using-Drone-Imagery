import React, { useEffect, useState } from "react";
import { getToken } from "../services/api";

/**
 * Resolve an API image URL via Bearer-authenticated fetch so JWT tokens never appear in query strings.
 */
export function useAuthorizedImageUrl(sourceUrl: string): string {
  const [resolvedUrl, setResolvedUrl] = useState<string>("");

  useEffect(() => {
    if (!sourceUrl) {
      setResolvedUrl("");
      return;
    }
    const token = getToken();
    const isApiPreview =
      (sourceUrl.includes("/datasets/") && sourceUrl.includes("/preview-image")) ||
      sourceUrl.includes("/training/samples/");
    if (!token || !isApiPreview) {
      setResolvedUrl(sourceUrl);
      return;
    }

    let revokedUrl = "";
    const controller = new AbortController();

    fetch(sourceUrl, {
      headers: { Authorization: `Bearer ${token}` },
      signal: controller.signal,
    })
      .then(async (res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const blob = await res.blob();
        revokedUrl = URL.createObjectURL(blob);
        setResolvedUrl(revokedUrl);
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setResolvedUrl("");
        }
      });

    return () => {
      controller.abort();
      if (revokedUrl) {
        URL.revokeObjectURL(revokedUrl);
      }
    };
  }, [sourceUrl]);

  return resolvedUrl;
}

type AuthorizedImageProps = React.ImgHTMLAttributes<HTMLImageElement> & {
  src: string;
};

export const AuthorizedImage: React.FC<AuthorizedImageProps> = ({ src, alt, ...rest }) => {
  const authorizedSrc = useAuthorizedImageUrl(src);
  if (!authorizedSrc) {
    return (
      <div
        role="img"
        aria-label={alt || "Loading dataset preview"}
        className="flex h-48 w-full items-center justify-center text-xs text-[#C9C1B1]"
      >
        Loading preview...
      </div>
    );
  }
  return <img src={authorizedSrc} alt={alt} {...rest} />;
};
