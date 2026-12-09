import React, { useState } from "react";
import { AuthorizedImage, useAuthorizedImageUrl } from "./AuthorizedImage";

interface Props {
  leftImageUrl: string;
  rightImageUrl: string;
  leftLabel?: string;
  rightLabel?: string;
}

export const SwipeComparison: React.FC<Props> = ({
  leftImageUrl,
  rightImageUrl,
  leftLabel = "Original Orthophoto",
  rightLabel = "Enhanced / Edge Overlay",
}) => {
  const [splitPct, setSplitPct] = useState(50);
  const authorizedLeft = useAuthorizedImageUrl(leftImageUrl);
  const authorizedRight = useAuthorizedImageUrl(rightImageUrl);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between text-xs text-[#D5CCB9]">
        <span className="font-medium text-[#E9E2D3]">{leftLabel}</span>
        <span className="font-mono text-[11px] text-[#C49BFF]">Swipe: {splitPct}%</span>
        <span className="font-medium text-[#E9E2D3]">{rightLabel}</span>
      </div>
      <div className="relative w-full h-72 overflow-hidden rounded-xl border border-[#E9E2D3]/18 bg-[#15241E] select-none">
        {authorizedRight ? (
          <img
            src={authorizedRight}
            alt={rightLabel}
            className="absolute inset-0 h-full w-full object-contain"
          />
        ) : (
          <AuthorizedImage
            src={rightImageUrl}
            alt={rightLabel}
            className="absolute inset-0 h-full w-full object-contain"
          />
        )}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
        >
          {authorizedLeft ? (
            <img
              src={authorizedLeft}
              alt={leftLabel}
              className="h-full w-full object-contain"
            />
          ) : (
            <AuthorizedImage
              src={leftImageUrl}
              alt={leftLabel}
              className="h-full w-full object-contain"
            />
          )}
        </div>
        <div
          className="absolute top-0 bottom-0 w-0.5 bg-[#8B45F7] shadow"
          style={{ left: `${splitPct}%` }}
        />
      </div>
      <input
        type="range"
        min={0}
        max={100}
        value={splitPct}
        onChange={(e) => setSplitPct(Number(e.target.value))}
        className="w-full accent-[#8B45F7]"
      />
    </div>
  );
};
