import imageio.v2 as imageio
import pytest
import torch

from utils.video_io import write_latents_mp4_atomic


class TinyVAE:
    @staticmethod
    def decoded_frame_count(latent_frames):
        return 4 * latent_frames - 3

    def iter_decode_to_pixel_chunks(self, latents, *, latent_chunk_size):
        frames = self.decoded_frame_count(latents.shape[1])
        yield torch.zeros(1, frames, 3, 16, 16)


@pytest.mark.parametrize("record_timings", [False, True])
def test_real_mp4_writer_roundtrip(tmp_path, record_timings):
    path = tmp_path / "sample.mp4"
    timings = {} if record_timings else None
    count = write_latents_mp4_atomic(
        path, torch.zeros(1, 3, 16, 2, 2), TinyVAE(), timings=timings
    )
    assert count == 9
    reader = imageio.get_reader(path)
    try:
        assert reader.count_frames() == 9
        assert reader.get_data(0).shape == (16, 16, 3)
    finally:
        reader.close()
    assert not path.with_name("sample.tmp.mp4").exists()
    if record_timings:
        assert set(timings) == {
            "vae_decode_seconds", "pixel_transfer_seconds", "video_write_seconds"
        }
        assert all(seconds >= 0 for seconds in timings.values())


@pytest.mark.parametrize("failure", ["append", "close"])
def test_video_writer_failure_closes_decoder_and_removes_partial_file(
    tmp_path, monkeypatch, failure
):
    class TracingVAE(TinyVAE):
        closed = False

        def iter_decode_to_pixel_chunks(self, latents, *, latent_chunk_size):
            try:
                yield from super().iter_decode_to_pixel_chunks(
                    latents, latent_chunk_size=latent_chunk_size
                )
            finally:
                self.closed = True

    class FailingWriter:
        closed = False

        def append_data(self, _frame):
            if failure == "append":
                raise RuntimeError("encoder failed")

        def close(self):
            self.closed = True
            if failure == "close":
                raise RuntimeError("encoder failed")

    path = tmp_path / "sample.mp4"
    temporary = tmp_path / "sample.tmp.mp4"
    writer = FailingWriter()
    vae = TracingVAE()

    def get_writer(filename, **_kwargs):
        assert filename == temporary
        temporary.write_bytes(b"partial video")
        return writer

    monkeypatch.setattr(imageio, "get_writer", get_writer)
    with pytest.raises(RuntimeError, match="encoder failed"):
        write_latents_mp4_atomic(
            path, torch.zeros(1, 3, 16, 2, 2), vae, timings={}
        )
    assert vae.closed and writer.closed
    assert not path.exists() and not temporary.exists()


def test_temporary_video_symlink_is_never_followed(tmp_path):
    protected = tmp_path / "protected.bin"
    protected.write_bytes(b"keep")
    (tmp_path / "sample.tmp.mp4").symlink_to(protected)
    with pytest.raises(FileExistsError):
        write_latents_mp4_atomic(tmp_path / "sample.mp4", torch.zeros(1, 3, 16, 2, 2), TinyVAE())
    assert protected.read_bytes() == b"keep"
