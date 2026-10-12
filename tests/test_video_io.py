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


def test_real_mp4_writer_roundtrip(tmp_path):
    path = tmp_path / "sample.mp4"
    count = write_latents_mp4_atomic(path, torch.zeros(1, 3, 16, 2, 2), TinyVAE())
    assert count == 9
    reader = imageio.get_reader(path)
    try:
        assert reader.count_frames() == 9
        assert reader.get_data(0).shape == (16, 16, 3)
    finally:
        reader.close()
    assert not path.with_name("sample.tmp.mp4").exists()


def test_temporary_video_symlink_is_never_followed(tmp_path):
    protected = tmp_path / "protected.bin"
    protected.write_bytes(b"keep")
    (tmp_path / "sample.tmp.mp4").symlink_to(protected)
    with pytest.raises(FileExistsError):
        write_latents_mp4_atomic(tmp_path / "sample.mp4", torch.zeros(1, 3, 16, 2, 2), TinyVAE())
    assert protected.read_bytes() == b"keep"
