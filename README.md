# Visual Steering VLMs with SAEs

Adding the ability to steer VLMs at test time using vector steering with SAEs. The SAEs are used to upweight relevant visual features in an input image, improving its classification ability. In this case we use RAG to retreive top-k relevant images to create steering vectors for classification.

## Related Work and Citation
If you find this repository useful, please consider checking out our [previous paper](https://arxiv.org/pdf/2411.14982) on applying Sparse Autoencoders (SAE) to Large Multimodal Models, accepted at ICCV 2025.

You can cite our work as follows:
```shell
@misc{zhang2024largemultimodalmodelsinterpret,
      title={Large Multi-modal Models Can Interpret Features in Large Multi-modal Models},
      author={Kaichen Zhang and Yifei Shen and Bo Li and Ziwei Liu},
      year={2024},
      eprint={2411.14982},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2411.14982},
}
```


## Future TODOs
- [ ] Caching Sparse features to db
- [ ] Steering Sae
- [ ] Auto-Interp for Sae features
- [ ] More Sae and More training Cases!
