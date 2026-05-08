import type { FC } from "react";
import type { VideoMeta } from "@/lib/types";

interface Props {
  video: VideoMeta;
}

const VideoMetadataCard: FC<Props> = ({ video }) => {
  const title = video.title ?? "Untitled video";
  const channel = video.channel ?? "Unknown channel";
  const youtubeUrl = `https://www.youtube.com/watch?v=${video.video_id}`;

  return (
    <div className="rounded border border-zinc-200 bg-white p-4">
      <h2 className="text-lg font-semibold text-zinc-900">{title}</h2>
      <p className="mt-1 text-sm text-zinc-500">{channel}</p>
      <a
        href={youtubeUrl}
        target="_blank"
        rel="noopener noreferrer"
        className="mt-2 inline-block text-sm text-blue-600 underline hover:text-blue-800"
      >
        Watch on YouTube ↗
      </a>
    </div>
  );
};

export default VideoMetadataCard;
